#include "llama-graph.h"
#include "../ggml/src/ggml-attn-mask.h"
#include "../ggml/src/ggml-impl.h"
#include "ggml-ledger.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-sampler.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-kv-cache-kpool.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"

#include <cassert>
#include <cfloat>
#include <cmath>
#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>

// dedup helpers

static ggml_tensor * build_attn_inp_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        bool force_f16 = false,
        bool allow_packed = true) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    // flash attention and the lightning indexer require an f16 mask; attn_mask_bits packs a flash attention mask to one bit per
    // cell (GGML_TYPE_I16, 16 cells per element)
    const bool bits = allow_packed && !force_f16 && cparams.flash_attn && cparams.attn_mask_bits;
    const auto type = bits ? GGML_TYPE_I16 : (cparams.flash_attn || force_f16) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    GGML_ASSERT(!bits || n_kv % 16 == 0);

    if (bits && n_stream == 1 && cparams.n_seq_devices == 1 && !mctx->is_full()) {
        if (ggml_tensor * base = mctx->get_kv()->get_resident_kq_mask(n_kv, n_tokens)) {
            const int64_t n_words = n_kv / 16;
            const size_t  nb1     = (size_t) n_words * sizeof(int16_t);
            ggml_tensor * res = ggml_view_4d(ctx, base, n_words, n_tokens, 1, 1, nb1, nb1 * n_tokens, nb1 * n_tokens, 0);
            ggml_set_name(res, "attn_inp_kq_mask");
            return res;
        }
    }

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, bits ? n_kv/16 : n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    if (cparams.n_seq_devices > 1) {
        const auto counts = ubatch.device_seqs(cparams.n_seq_devices);
        ggml_backend_meta_split_input(res, 3, counts.data(), counts.size());
    }

    return res;
}

static std::optional<graph_miss_reason> kq_mask_error(
        ggml_tensor * kq_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams, bool swa) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    if ((kq_mask->type == GGML_TYPE_I16 ? 16*kq_mask->ne[0] : kq_mask->ne[0]) != n_kv) {
        return swa ? graph_miss_reason::kv_extent_swa : graph_miss_reason::kv_extent_base;
    }
    if (kq_mask->ne[1] != n_tokens/n_stream || kq_mask->ne[2] != 1 || kq_mask->ne[3] != n_stream) {
        return graph_miss_reason::mask_layout;
    }
    return {};
}

static bool can_reuse_kq_mask(ggml_tensor * kq_mask, const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch, const llama_cparams & cparams) {
    return !kq_mask_error(kq_mask, mctx, ubatch, cparams, false);
}

// For a mask built by build_attn_inp_attn_mask only: it holds a mask to the layout the step would be built with, rows
// or none. An input whose mask is always built without rows (build_attn_inp_kq_mask: the K-only, MSA, indexer and
// iSWA inputs and the hybrids over them) checks its raw mask with can_reuse_kq_mask. Upstream v1.0.0 checks those
// here too, and with rows enabled on a unified cache none of their graphs is ever reused
static std::optional<graph_miss_reason> attn_mask_error(
        const llm_attn_mask & attn_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams, bool swa) {
    const uint32_t n_kv_rows = cparams.fused_kv_rows ? mctx->get_n_kv_rows() : 0;
    const uint32_t n_slices  = llama_kv_cache::get_n_kv_slices(ubatch);
    const auto     n_tokens  = ubatch.n_tokens;

    // the current ubatch uses rows only when rows are enabled and it can split into streams
    const bool use_rows = n_kv_rows > 0 && n_slices > 0;

    // the previous mask and the current ubatch must agree on the layout
    if (use_rows != (attn_mask.rows != nullptr)) {
        return graph_miss_reason::mask_layout;
    }

    if (!use_rows) {
        return kq_mask_error(attn_mask.raw, mctx, ubatch, cparams, swa);
    }

    if (attn_mask.n_kv != mctx->get_n_kv()) {
        return swa ? graph_miss_reason::kv_extent_swa : graph_miss_reason::kv_extent_base;
    }
    if (attn_mask.rows->ne[0] != n_kv_rows || attn_mask.rows->ne[1] != n_slices ||
            attn_mask.raw->ne[0] != n_kv_rows || attn_mask.raw->ne[1] != n_tokens/n_slices || attn_mask.raw->ne[3] != n_slices) {
        return graph_miss_reason::mask_layout;
    }
    return {};
}

static bool can_reuse_attn_mask(const llm_attn_mask & mask, const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch, const llama_cparams & cparams) {
    return !attn_mask_error(mask, mctx, ubatch, cparams, false);
}

// KQ mask over the cell lists of kv_rows, or over the whole cache if kv_rows is not used
static llm_attn_mask build_attn_inp_attn_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    llm_attn_mask attn_mask;

    attn_mask.n_kv = mctx->get_n_kv();

    const uint32_t n_kv_rows = cparams.fused_kv_rows ? mctx->get_n_kv_rows() : 0;

    if (n_kv_rows == 0) {
        attn_mask.rows = nullptr;
        attn_mask.raw = build_attn_inp_kq_mask(ctx, mctx, ubatch, cparams);
    } else {
        const uint32_t n_slices = llama_kv_cache::get_n_kv_slices(ubatch);

        attn_mask.rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_rows, n_slices);
        ggml_set_input(attn_mask.rows);
        ggml_set_name(attn_mask.rows, "attn_inp_kv_rows");

        attn_mask.raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_rows, ubatch.n_tokens/n_slices, 1, n_slices);
        ggml_set_input(attn_mask.raw);
        ggml_set_name(attn_mask.raw, "attn_inp_kq_mask");
    }

    return attn_mask;
}

// impl

namespace {

thread_local ggml_backend_sched_t g_active_input_sched = nullptr;

struct scoped_input_sched {
    ggml_backend_sched_t prev;
    explicit scoped_input_sched(ggml_backend_sched_t sched) : prev(g_active_input_sched) {
        g_active_input_sched = sched;
    }
    ~scoped_input_sched() {
        g_active_input_sched = prev;
    }
};

void set_input_tensor(ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (g_active_input_sched != nullptr) {
        ggml_backend_sched_set_tensor_staged(g_active_input_sched, tensor, data, offset, size);
    } else {
        ggml_backend_tensor_set(tensor, data, offset, size);
    }
}

} // namespace

void llm_graph_input_dspark_logsnr::set_input(const llama_ubatch * ubatch) {
    // v_feat was precomputed at graph-build time and does not depend on the ubatch
    GGML_UNUSED(ubatch);
    if (feat && !v_feat.empty()) {
        GGML_ASSERT((int64_t) v_feat.size() == ggml_nelements(feat));
        set_input_tensor(feat, v_feat.data(), 0, ggml_nbytes(feat));
    }
}

bool llm_graph_input_dspark_logsnr::can_reuse(const llm_graph_params & params) {
    // v_feat is a function of n_tokens and n_seqs_unq, both already checked by
    // llm_graph_params::allow_reuse, and of min/max_log_snr, fixed per model
    return feat && feat->ne[1] == params.ubatch.n_tokens;
}

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token) {
        const int64_t n_tokens = ubatch->n_tokens;

        set_input_tensor(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    }

    if (ubatch->embd_row && embd_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        set_input_tensor(embd_rows, ubatch->embd_row, 0, n_tokens*ggml_element_size(embd_rows));
    }

    if (ubatch->embd && embd && !ubatch->is_mixed()) {
        GGML_ASSERT(n_embd == embd->ne[0]);

        const int64_t n_tokens = ubatch->n_tokens;

        set_input_tensor(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }

    if (ubatch->is_mixed() && embd) {
        GGML_ASSERT(mixed_tokens && mixed_slots && mixed_embd && "mixed token/embd ubatch is not supported here");

        std::vector<int32_t> ids;
        std::vector<int64_t> slots;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            if (!ubatch->type[i]) {
                ids.push_back(ubatch->token[i]);
                slots.push_back(i);
            }
        }
        GGML_ASSERT((int64_t) ids.size() == mixed_tokens->ne[0]);
        GGML_ASSERT(n_embd == mixed_embd->ne[0]);

        set_input_tensor(mixed_tokens, ids.data(),    0, ggml_nbytes(mixed_tokens));
        set_input_tensor(mixed_slots,  slots.data(),  0, ggml_nbytes(mixed_slots));
        set_input_tensor(mixed_embd,   ubatch->embd,  0, ggml_nbytes(mixed_embd));
    }

    if (scale_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        std::vector<float> data(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[i]);
            data[i] = is_embd ? 1.0f : scale_tok;
        }
        set_input_tensor(scale_rows, data.data(), 0, ggml_nbytes(scale_rows));
    }
}

// number of token rows of the mixed path, a non-mixed ubatch is sized for the worst case
static int64_t llm_graph_n_tok_rows(const llama_ubatch & ubatch) {
    if (!ubatch.is_mixed()) {
        return ubatch.n_tokens;
    }
    int64_t n = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        n += !ubatch.type[i];
    }
    return n;
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (embd   &&   embd->ne[1] == params.ubatch.n_tokens);
    res &= (!mixed_tokens) || mixed_tokens->ne[0] == llm_graph_n_tok_rows(params.ubatch);
    res &= (!mixed_embd)   || mixed_embd->ne[1]   == params.ubatch.n_tokens;
    res &= (!scale_rows) || scale_rows->ne[1] == params.ubatch.n_tokens;
    res &= (!params.ubatch.embd_row) || (embd_rows && embd_rows->ne[0] == params.ubatch.n_tokens);

    return res;
}

void llm_graph_input_embd_h::set_input(const llama_ubatch * ubatch) {
    ASSERT_EMBD_OR_TOKEN(*ubatch);

    const int64_t n_tokens = ubatch->n_tokens;

    if (ubatch->token) {
        set_input_tensor(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    } else {
        // note: mtmd embedding input goes through here
        GGML_ASSERT(ubatch->embd);
        GGML_ASSERT(n_embd == embd->ne[0]);

        set_input_tensor(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }

    if (h_rows) {
        GGML_ASSERT(ubatch->data && ubatch->data->embd_state_row.size() == (size_t) n_tokens);
        set_input_tensor(h_rows, ubatch->data->embd_state_row.data(), 0, n_tokens*ggml_element_size(h_rows));
        return;
    }

    if (h == nullptr) {
        // the graph reads its state rows from the NextN store on the device (llm_graph_input_nextn)
        return;
    }

    GGML_ASSERT(ubatch->embd_state && "this graph requires a state embedding, see llama_batch_ext_set_embd_state()");
    GGML_ASSERT(n_embd_state == h->ne[0]);

    set_input_tensor(h, ubatch->embd_state, 0, n_tokens*n_embd_state*ggml_element_size(h));
}

bool llm_graph_input_embd_h::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token)      || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)       || (embd   && embd->ne[1]   == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd_state) || (h      && h->ne[1]      == params.ubatch.n_tokens);

    const bool has_rows = params.ubatch.data && !params.ubatch.data->embd_state_row.empty();
    res &= has_rows == (h_rows != nullptr);
    res &= !has_rows || h_rows->ne[0] == params.ubatch.n_tokens;

    return res;
}

void llm_graph_input_nextn::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(ubatch->idx && nextn.base && "the MTP store needs each row's batch index");

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t base     = *nextn.base;

    if (nextn.mode == LLM_GRAPH_NEXTN_WRITE) {
        std::vector<int64_t> data(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(ubatch->idx[i] < nextn.n_batch);
            data[i] = base + ubatch->idx[i];
            if (nextn.n_devices > 1) {
                const int64_t half = base/(nextn.n_batch + nextn.n_carry);
                nextn.owners->at(half*nextn.n_batch + ubatch->idx[i]) = ubatch->seq_id[i][0] % nextn.n_devices;
            }
        }
        set_input_tensor(rows, data.data(), 0, n_tokens*ggml_element_size(rows));
        return;
    }

    GGML_ASSERT(nextn.mode == LLM_GRAPH_NEXTN_READ && nextn.src);
    std::vector<int32_t> data(n_tokens);
    for (int64_t i = 0; i < n_tokens; ++i) {
        GGML_ASSERT((size_t) ubatch->idx[i] < nextn.src->size());
        const int32_t s = (*nextn.src)[ubatch->idx[i]];
        GGML_ASSERT(s < nextn.n_batch && -int64_t(s) <= nextn.n_carry);
        const bool owned = s < 0 && -int64_t(s) - 1 >= nextn.n_host;
        data[i] = (int32_t) (s >= 0 ? base + s : (owned ? 0 : base) + nextn.n_batch - s - 1);
        if (nextn.n_devices > 1) {
            const uint32_t owner = ubatch->seq_id[i][0] % nextn.n_devices;
            if (s >= 0) {
                const int64_t half = base/(nextn.n_batch + nextn.n_carry);
                GGML_ASSERT(nextn.owners->at(half*nextn.n_batch + s) == owner);
            } else if (!owned) {
                const int64_t n_embd = nextn.store->ne[0];
                const int64_t carry_row = -int64_t(s) - 1;
                GGML_ASSERT(nextn.carry && (carry_row + 1)*n_embd <= (int64_t) nextn.carry->size());
                const int64_t row = owner*2*(nextn.n_batch + nextn.n_carry) + data[i];
                ggml_backend_tensor_set(nextn.store, nextn.carry->data() + carry_row*n_embd,
                        row*nextn.store->nb[1], nextn.store->nb[1]);
            }
        }
    }
    set_input_tensor(rows, data.data(), 0, n_tokens*ggml_element_size(rows));
}

bool llm_graph_input_nextn::can_reuse(const llm_graph_params & params) {
    return rows && rows->ne[0] == params.ubatch.n_tokens &&
        params.nextn.mode == nextn.mode && params.nextn.store == nextn.store;
}

void llm_graph_input_batch_idxs::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ubatch->data && ubatch->data->batch_idxs.size() == (size_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(idxs->buffer));

    int64_t * data = (int64_t *) idxs->data;
    for (int64_t i = 0; i < n_tokens; ++i) {
        data[i] = ubatch->data->batch_idxs[i];
    }
}

bool llm_graph_input_batch_idxs::can_reuse(const llm_graph_params & params) {
    return idxs->ne[0] == params.ubatch.n_tokens;
}

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && pos) {
        const int64_t n_tokens = ubatch->n_tokens;

        const bool has_embd = ubatch->is_mixed() || ubatch->token == nullptr;
        if (rope_section_order == LLAMA_ROPE_SECTION_ORDER_TYXZ || !has_embd) {
            set_input_tensor(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(pos));
            return;
        }

        // input is always [t, y, x, z]
        // token entries are expanded by the batch to [p, p, p, 0]
        GGML_ASSERT(n_pos_per_embd == 4);

        // slot index per section, slots are t = 0, y = 1, x = 2, z = 3
        std::array<int64_t, 4> slot_of_section = { 0, 1, 2, 3 };
        switch (rope_section_order) {
            case LLAMA_ROPE_SECTION_ORDER_TYXZ: break;
            case LLAMA_ROPE_SECTION_ORDER_ZYXT: slot_of_section = { 3, 1, 2, 0 }; break;
            default: GGML_ABORT("unsupported rope section order");
        }

        std::vector<llama_pos> pos_data(n_tokens*n_pos_per_embd);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = ubatch->is_mixed() ? ubatch->type[i] != 0 : true;
            for (int64_t s = 0; s < 4; ++s) {
                const int64_t slot = is_embd ? slot_of_section[s] : s;
                pos_data[s*n_tokens + i] = ubatch->pos[slot*n_tokens + i];
            }
        }
        set_input_tensor(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
    }
}

bool llm_graph_input_pos::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= pos->ne[0] == params.ubatch.n_tokens*n_pos_per_embd;

    return res;
}

void llm_graph_input_attn_temp::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && attn_scale) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(f_attn_temp_scale != 0.0f);
        GGML_ASSERT(n_attn_temp_floor_scale != 0);

        std::vector<float> attn_scale_data(n_tokens, 0.0f);
        if (attn_temp_pow) {
            // (1 + (pos + offset) / length) ^ power
            for (int i = 0; i < n_tokens; ++i) {
                const double pos = ubatch->pos[i];
                attn_scale_data[i] = (float) std::exp((double) f_attn_temp_scale *
                    std::log1p((pos + f_attn_temp_offset) / (double) n_attn_temp_floor_scale));
            }
        } else {
            for (int i = 0; i < n_tokens; ++i) {
                const float pos = ubatch->pos[i];
                attn_scale_data[i] = std::log(
                    std::floor((pos + f_attn_temp_offset) / n_attn_temp_floor_scale) + 1.0
                ) * f_attn_temp_scale + 1.0;
            }
        }

        set_input_tensor(attn_scale, attn_scale_data.data(), 0, n_tokens*ggml_element_size(attn_scale));
    }
}

bool llm_graph_input_attn_temp::can_reuse(const llm_graph_params & params) {
    // only the power form opts in; the log form keeps no reuse
    return attn_temp_pow && attn_scale != nullptr && attn_scale->ne[2] == params.ubatch.n_tokens;
}

void llm_graph_input_pos_bucket::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(pos_bucket->buffer));
        GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

        int32_t * data = (int32_t *) pos_bucket->data;

        for (int j = 0; j < n_tokens; ++j) {
            for (int i = 0; i < n_tokens; ++i) {
                data[j*n_tokens + i] = llama_relative_position_bucket(ubatch->pos[i], ubatch->pos[j], hparams.n_rel_attn_bkts, true);
            }
        }
    }
}

void llm_graph_input_pos_bucket_kv::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        mctx->set_input_pos_bucket(pos_bucket, ubatch);
    }
}

void llm_graph_input_out_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(out_ids);

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer));
    int32_t * data = (int32_t *) out_ids->data;

    if (cparams.n_seq_devices > 1) {
        int32_t first = 0;
        int32_t out = 0;
        for (int32_t i = 0; i < n_tokens; ++i) {
            if (i > 0 && ubatch->seq_id[i][0] % cparams.n_seq_devices !=
                         ubatch->seq_id[i - 1][0] % cparams.n_seq_devices) {
                first = i;
            }
            if (n_outputs == n_tokens || ubatch->output[i]) {
                data[out++] = i - first;
            }
        }
        GGML_ASSERT((int64_t) out == n_outputs);
        return;
    }

    if (n_outputs == n_tokens) {
        for (int i = 0; i < n_tokens; ++i) {
            data[i] = i;
        }

        return;
    }

    GGML_ASSERT(ubatch->output);

    int n_outputs = 0;

    for (int i = 0; i < n_tokens; ++i) {
        if (ubatch->output[i]) {
            data[n_outputs++] = i;
        }
    }
}

bool llm_graph_input_out_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= n_outputs == params.n_outputs;

    return res;
}

void llm_graph_input_moe_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(ggml_backend_buffer_is_host(ids->buffer));

    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    // seed from the position: new ids for each step, also when the graph is rebuilt
    std::mt19937 rng(ubatch->pos ? (uint32_t) ubatch->pos[0] : 0);

    std::vector<int32_t> perm(n_expert);
    std::iota(perm.begin(), perm.end(), 0);

    int32_t * data = (int32_t *) ids->data;

    // partial Fisher-Yates: n_used distinct experts per token
    for (int64_t i = 0; i < n_tokens; ++i) {
        for (int64_t j = 0; j < n_used; ++j) {
            std::swap(perm[j], perm[j + rng() % (n_expert - j)]);
            data[i*n_used + j] = perm[j];
        }
    }
}

bool llm_graph_input_moe_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= ids->ne[1] == params.ubatch.n_tokens;

    return res;
}

void llm_graph_input_mean::set_input(const llama_ubatch * ubatch) {
    if (cparams.embeddings   &&
       (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK )) {

        const int64_t n_tokens     = ubatch->n_tokens;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

        GGML_ASSERT(mean);
        GGML_ASSERT(ggml_backend_buffer_is_host(mean->buffer));

        float * data = (float *) mean->data;
        memset(mean->data, 0, n_tokens*n_seqs_unq*ggml_element_size(mean));

        std::vector<uint64_t> sums(n_seqs_unq, 0);
        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                sums[seq_idx] += ubatch->n_seq_tokens;
            }
        }

        std::vector<float> div(n_seqs_unq, 0.0f);
        for (int s = 0; s < n_seqs_unq; ++s) {
            const uint64_t sum = sums[s];
            if (sum > 0) {
                div[s] = 1.0f/float(sum);
            }
        }

        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                for (int j = 0; j < n_seq_tokens; ++j) {
                    data[seq_idx*n_tokens + i + j] = div[seq_idx];
                }
            }
        }
    }
}

void llm_graph_input_cls::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens     = ubatch->n_tokens;
    const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

    if (cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST
    )) {
        GGML_ASSERT(cls);
        GGML_ASSERT(ggml_backend_buffer_is_host(cls->buffer));

        uint32_t * data = (uint32_t *) cls->data;
        memset(cls->data, 0, n_seqs_unq*ggml_element_size(cls));

        std::vector<int> target_pos(n_seqs_unq, -1);
        std::vector<int> target_row(n_seqs_unq, -1);

        const bool last = (
             cparams.pooling_type == LLAMA_POOLING_TYPE_LAST ||
            (cparams.pooling_type == LLAMA_POOLING_TYPE_RANK && cparams.causal_attn)
        );

        for (int i = 0; i < n_tokens; ++i) {
            const llama_pos pos = ubatch->pos[i];

            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                if (
                    (target_pos[seq_idx] == -1) ||
                    ( last && pos >= target_pos[seq_idx]) ||
                    (!last && pos <  target_pos[seq_idx])
                ) {
                    target_pos[seq_idx] = pos;
                    target_row[seq_idx] = i;
                }
            }
        }

        for (int s = 0; s < n_seqs_unq; ++s) {
            if (target_row[s] >= 0) {
                data[s] = target_row[s];
            }
        }
    }
}

// Whether the memory keeps a row a sequence: with several sequence devices, and on one device under
// LLAMA_RS_FIXED_ROWS=1 for the architectures of llm_arch_rs_by_row
static bool rs_fixed_rows(const llama_memory_recurrent_context * mctx) {
    return mctx->is_fixed_rows();
}

bool llm_graph_input_rs::fixed_rows() const {
    return rs_fixed_rows(mctx);
}

void llm_graph_input_rs::set_input_rs(const llama_memory_recurrent_context * mctx_cur, const llama_ubatch * ubatch) {
    const int64_t n_rs = mctx_cur->get_n_rs();

    if (s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));
        int32_t * data = (int32_t *) s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx_cur->s_copy(i);
        }
    }

    if (s_write_rows) {
        GGML_ASSERT(ggml_backend_buffer_is_host(s_write_rows->buffer));
        int64_t * data = (int64_t *) s_write_rows->data;

        // destination cache row of (snapshot slot s, seq i) = s*mem_size + head + i,
        // matching the strided-cpy destination of the legacy gathered path
        const uint32_t mem_size = mctx_cur->get_size();
        const uint32_t rs_head  = mctx_cur->get_head();
        const int64_t  n_seqs   = ubatch->n_seqs;

        for (int64_t r = 0; r < s_write_rows->ne[0]; ++r) {
            data[r] = (r / n_seqs) * (int64_t) mem_size + (int64_t) rs_head + (r % n_seqs);
        }
    }
    // the row each state of the batch is written to: its set's sequence, or every sequence of its set where the graph
    // writes a row a sequence (build_rs_store_local), in the sets' order
    std::vector<int32_t> group;
    for (uint32_t snapshot = 0; snapshot < s_write_local.size(); ++snapshot) {
        ggml_tensor * rows = s_write_local[snapshot];
        if (!rows) { continue; }
        const bool every_owner = rows->ne[0] != (int64_t) ubatch->n_seqs;
        std::vector<int64_t> data;
        group.clear();
        for (uint32_t s = 0; s < ubatch->n_seqs; ++s) {
            const uint32_t i = s*ubatch->n_seq_tokens;
            for (int32_t j = 0; j < (every_owner ? ubatch->n_seq_id[i] : 1); ++j) {
                data.push_back(mctx_cur->s_write(ubatch->seq_id[i][j], snapshot));
                group.push_back(s);
            }
        }
        GGML_ASSERT((int64_t) data.size() == rows->ne[0]);
        ggml_backend_tensor_set(rows, data.data(), 0, ggml_nbytes(rows));
    }
    if (s_write_group) {
        GGML_ASSERT((int64_t) group.size() == s_write_group->ne[0]);
        ggml_backend_tensor_set(s_write_group, group.data(), 0, ggml_nbytes(s_write_group));
    }
}

std::optional<graph_miss_reason> llm_graph_input_rs::reuse_error_rs(const llama_memory_recurrent_context * mctx_cur, const llm_graph_params & params) {
    const int64_t n_write = s_write_rows ?
        std::min<int64_t>(params.ubatch.n_seq_tokens, s_write_K) * params.ubatch.n_seqs : 0;

    const bool ok_copy  = s_copy->ne[0] == mctx_cur->get_n_rs();
    const bool ok_main  = s_copy_main->ne[0]  == params.ubatch.n_seqs;
    const bool ok_write = !s_write_rows || s_write_rows->ne[0] == n_write;
    // a graph over a row a sequence on one device holds no head: its rows are inputs. Several devices keep the check
    const bool ok_head  = (rs_fixed_rows(mctx_cur) && mctx_cur->n_devices() == 1) || head == mctx_cur->get_head();
    const bool ok_rs_z  = !rs_z_baked || rs_z == mctx_cur->get_rs_z();

    const bool res = ok_copy && ok_main && ok_write && ok_head && ok_rs_z;

    // LLAMA_GRAPH_INPUT_DEBUG=2: which of the checks refused, with both sides of the ones baked into the graph
    if (debug > 1 && !res) {
        LLAMA_LOG_DEBUG("%s: s_copy=%d main=%d write=%d (%lld vs %lld) head=%d (%u vs %u) "
                "rs_z=%d (%d vs %d, baked %d), n_rs %u, ubatch %u tokens x %u seqs\n", __func__,
                ok_copy, ok_main, ok_write, (long long) (s_write_rows ? s_write_rows->ne[0] : 0), (long long) n_write,
                ok_head, head, mctx_cur->get_head(), ok_rs_z, rs_z, mctx_cur->get_rs_z(), rs_z_baked,
                mctx_cur->get_n_rs(), params.ubatch.n_seq_tokens, params.ubatch.n_seqs);
    }

    if (!ok_copy || !ok_main || !ok_write) { return graph_miss_reason::recurrent_extent; }
    if (!ok_head) { return graph_miss_reason::recurrent_head; }
    if (!ok_rs_z) { return graph_miss_reason::recurrent_zero; }
    return {};
}

void llm_graph_input_rs::set_input(const llama_ubatch * ubatch) {
    set_input_rs(mctx, ubatch);
}

std::optional<graph_miss_reason> llm_graph_input_rs::reuse_error(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_recurrent_context *>(params.mctx);

    this->mctx = mctx;

    return reuse_error_rs(mctx, params);
}

void llm_graph_input_cross_embd::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (cross_embd && !cross->v_embd.empty()) {
        assert(cross_embd->type == GGML_TYPE_F32);

        ggml_backend_tensor_set(cross_embd, cross->v_embd.data(), 0, ggml_nbytes(cross_embd));
    }
}

template <typename T>
static void print_mask(const T * data, int64_t n_tokens, int64_t n_kv, int64_t n_swa, llama_swa_type swa_type) {
    LLAMA_LOG_DEBUG("%s: === Attention mask ===\n", __func__);
    const char * swa_type_str = "unknown";

    switch (swa_type) {
        case LLAMA_SWA_TYPE_NONE:      swa_type_str = "LLAMA_SWA_TYPE_NONE"; break;
        case LLAMA_SWA_TYPE_STANDARD:  swa_type_str = "LLAMA_SWA_TYPE_STANDARD"; break;
        case LLAMA_SWA_TYPE_CHUNKED:   swa_type_str = "LLAMA_SWA_TYPE_CHUNKED"; break;
        case LLAMA_SWA_TYPE_SYMMETRIC: swa_type_str = "LLAMA_SWA_TYPE_SYMMETRIC"; break;
    };

    LLAMA_LOG_DEBUG("%s: n_swa : %d, n_kv: %d, swa_type: %s\n", __func__, (int)n_swa, (int)n_kv, swa_type_str);
    LLAMA_LOG_DEBUG("%s: '0' = can attend, '∞' = masked\n", __func__);
    LLAMA_LOG_DEBUG("%s: Rows = query tokens, Columns = key/value tokens\n\n", __func__);

    LLAMA_LOG_DEBUG("    ");
    for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
        LLAMA_LOG_DEBUG("%2d", j);
    }
    LLAMA_LOG_DEBUG("\n");

    for (int i = 0; i < std::min((int64_t)20, n_tokens); ++i) {
        LLAMA_LOG_DEBUG(" %2d ", i);
        for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
            float val = llama_cast<float>(data[i * n_kv + j]);
            if (val == -INFINITY) {
                LLAMA_LOG_DEBUG(" ∞");
            } else {
                LLAMA_LOG_DEBUG(" 0");
            }
        }
        LLAMA_LOG_DEBUG("\n");
    }
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = self_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](auto * data, int64_t ne, int n_swa, llama_swa_type swa_type, bool causal, const int32_t * group) {
        using T = std::remove_reference_t<decltype(*data)>;
        std::fill(data, data + ne, llama_cast<T>(-INFINITY));

        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            const llama_pos    p1 = ubatch->pos[i1];
            const int32_t      g1 = group ? group[i1] : 0;

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const llama_seq_id s0 = ubatch->seq_id[i0][0];
                const llama_pos p0    = ubatch->pos[i0];
                const int32_t   g0    = group ? group[i0] : 0;

                // mask different sequences
                if (s0 != s1) {
                    continue;
                }

                // mask other questions, see llama_batch_ext_set_decision_group()
                if (g0 != 0 && g1 != 0 && g0 != g1) {
                    continue;
                }

                // mask future tokens
                if (causal && p0 > p1) {
                    continue;
                }

                // apply SWA if any
                if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    continue;
                }

                data[idst + i0] = llama_cast<T>(hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f);
            }
        }

        if (debug) {
            print_mask(data, n_tokens, n_kv, n_swa, swa_type);
        }
    };

    // see llama_non_causal_type
    const bool causal     = cparams.causal_attn;
    const bool causal_swa = cparams.causal_attn || hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY;

    GGML_ASSERT(self_attn_mask.raw);
    GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask.raw->buffer));
    if (self_attn_mask.raw->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) self_attn_mask.raw->data, ggml_nelements(self_attn_mask.raw), 0, LLAMA_SWA_TYPE_NONE, causal, ubatch->decision_group);
    } else {
        fill_mask((float       *) self_attn_mask.raw->data, ggml_nelements(self_attn_mask.raw), 0, LLAMA_SWA_TYPE_NONE, causal, ubatch->decision_group);
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(self_attn_mask_swa.raw);
        GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask_swa.raw->buffer));
        if (self_attn_mask_swa.raw->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) self_attn_mask_swa.raw->data, ggml_nelements(self_attn_mask_swa.raw), hparams.n_swa, hparams.swa_type, causal_swa, nullptr);
        } else {
            fill_mask((float       *) self_attn_mask_swa.raw->data, ggml_nelements(self_attn_mask_swa.raw), hparams.n_swa, hparams.swa_type, causal_swa, nullptr);
        }
    }
}

void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {
    // the idxs are left unallocated when the KV cache is bypassed during training
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs, ubatch);
    }
    if (self_v_idxs && self_v_idxs->buffer) {
        mctx->set_input_v_idxs(self_v_idxs, ubatch);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    // (e.g. DFlash's KV-injection pass)
    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn, sched);
    }
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;
    this->sched = params.sched;

    const bool ok_idxs = self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    const bool ok_mask = can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);

    // LLAMA_GRAPH_INPUT_DEBUG=2: which check refused, with the graph's shapes against the step's
    if (debug > 1 && !(ok_idxs && ok_mask)) {
        LLAMA_LOG_DEBUG("%s: k_idxs=%d (%lld vs %u tokens) kq_mask=%d (%s %lld x %lld x %lld vs n_kv %lld, %u tokens, %u seqs)\n",
                __func__, ok_idxs, (long long) self_k_idxs->ne[0], params.ubatch.n_tokens, ok_mask,
                ggml_type_name(self_attn_mask.raw->type), (long long) self_attn_mask.raw->ne[0], (long long) self_attn_mask.raw->ne[1],
                (long long) self_attn_mask.raw->ne[3], (long long) mctx->get_n_kv(), params.ubatch.n_tokens,
                params.ubatch.n_seqs_unq);
    }

    return ok_idxs && ok_mask;
}

void llm_graph_input_attn_kv::input_lost() {
    if (mctx && mctx->get_kv()) {
        mctx->get_kv()->invalidate_delta_state();
    }
}

void llm_graph_input_attn_k::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);

    mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn, sched);
}

bool llm_graph_input_attn_k::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_context *>(params.mctx);
    sched = params.sched;

    return can_reuse_impl(params);
}

void llm_graph_input_attn_k::input_lost() {
    if (mctx && mctx->get_kv()) {
        mctx->get_kv()->invalidate_delta_state();
    }
}

bool llm_graph_input_attn_k::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_kq_mask(self_attn_mask.raw, mctx, params.ubatch, params.cparams);

    return res;
}

// the switches that keep the pool maps off the device's resident tables. Read at each call, as the builder read them:
// a caller sets LLAMA_KPOOL_RESIDENT_LEGACY around one context's decodes (test_glm_mtp_index's reference), and a value
// kept from the first call left that context on the resident tables
static bool kpool_resident_off() {
    return ggml_env_switch("LLAMA_KPOOL_RESIDENT_LEGACY") ||
        ggml_env_switch("LLAMA_KPOOL_INPUT_LEGACY") || ggml_env_switch("LLAMA_KPOOL_INPUT_CHECK") ||
        ggml_env_switch("LLAMA_KPOOL_MASK_HOST_LEGACY");
}

bool llm_graph_input_kpool::shared_pool(const llama_cparams & cparams, const llama_kpool_views & views) {
    return !views.packed_legacy && cparams.kv_unified && cparams.n_seq_max > 1 && cparams.n_seq_devices == 1;
}

bool llm_graph_input_kpool::shared_streams(
        const llama_kv_cache_context * mctx_attn,
        const llama_ubatch           & ubatch,
        const llama_cparams          & cparams,
        const llama_hparams          & hparams,
        uint32_t                       kpool,
        std::vector<llama_seq_id>    & seqs) {
    seqs.clear();

    if (kpool == 0 || kpool_resident_off() || mctx_attn->is_full() || ubatch.n_seqs_unq == 0) {
        return false;
    }

    const auto * kv    = mctx_attn->get_kv();
    auto       & views = kv->get_kpool_views();

    if (!shared_pool(cparams, views) || views.bank_unsupported ||
            !llama_kpool_shared_streams(kv->get_cells(ubatch.seq_id_unq[0]), ubatch, seqs, views.shared_cells_legacy)) {
        seqs.clear();
        return false;
    }

    const int64_t n_kv    = mctx_attn->get_n_kv();
    const int64_t n_pools = llama_kpool_n_pools_ubatch([kv](llama_seq_id s) -> const llama_kv_cells & {
        return kv->get_cells(s);
    }, ubatch, mctx_attn->get_n_kv_pool(), kpool, ubatch.n_seqs_unq, hparams.indexer_top_k,
            llama_kpool_pool_pad(mctx_attn->get_n_pad(), kpool));

    views.reserve_views(cparams.n_seq_max);
    views.begin();
    for (const llama_seq_id seq : seqs) {
        if (!views.serve(kv->get_cells(seq), seq, kpool, n_kv, n_pools)) {
            seqs.clear();
            return false;
        }
    }

    return true;
}

llm_graph_input_kpool_dims llm_graph_input_kpool::current_dims(
        const llama_kv_cache_context * mctx_attn,
        const llama_ubatch           & ubatch,
        const llama_cparams          & cparams,
        const llama_hparams          & hparams,
        uint32_t                       kpool,
        bool                           shared) {
    llm_graph_input_kpool_dims dims;

    if (kpool == 0) {
        return dims;
    }

    dims.n_kv     = mctx_attn->get_n_kv();
    dims.n_tokens = ubatch.n_tokens;
    dims.n_stream = cparams.kv_unified && !shared ? 1 : ubatch.n_seqs_unq;
    if (dims.n_stream < 1) {
        return dims;
    }
    dims.n_tps   = ubatch.n_tokens/dims.n_stream;
    dims.n_ps    = ubatch.n_seqs_unq/dims.n_stream;
    dims.n_pools = llama_kpool_n_pools_ubatch([kv = mctx_attn->get_kv()](llama_seq_id s) -> const llama_kv_cells & {
        return kv->get_cells(s);
    }, ubatch, mctx_attn->get_n_kv_pool(), kpool, dims.n_stream, hparams.indexer_top_k,
            llama_kpool_pool_pad(mctx_attn->get_n_pad(), kpool));
    dims.rebuild = mctx_attn->get_kv()->get_kpool_dirty(ubatch);
    dims.n_new_max = dims.rebuild ? dims.n_pools : dims.n_tps/kpool + dims.n_ps;
    dims.n_tail    = llama_kpool_tail_max([kv = mctx_attn->get_kv()](llama_seq_id s) -> const llama_kv_cells & {
        return kv->get_cells(s);
    }, ubatch, kpool);
    dims.scoring = llama_kpool_needs_scoring(dims.n_kv, cparams.n_ctx, hparams.indexer_top_k, kpool);
    dims.n_dump  = dims.scoring ? llama_kpool_select_k(dims.n_pools, hparams.indexer_top_k, kpool) : 0;

    return dims;
}

bool llm_graph_input_kpool::shapes_match(const llm_graph_input_kpool_dims & dims, const llm_graph_input_kpool & inp) {
    bool res = true;

    res &= dims.n_stream >= 1;
    res &= inp.k_idxs && inp.k_idxs->ne[0] == dims.n_tokens;

    // Crossing the dense span needs a different graph.
    res &= (inp.pool_cells != nullptr) == dims.scoring;
    if (inp.pool_cells == nullptr) {
        return res;
    }

    res &= inp.pool_cells->ne[0] == (int64_t) inp.kpool*(dims.n_pools + dims.n_dump);
    res &= inp.pool_cells->ne[1] == dims.n_stream;

    res &= inp.pool_bias->ne[0] == dims.n_pools;
    res &= inp.pool_bias->ne[1] == dims.n_tps;
    res &= inp.pool_bias->ne[2] == dims.n_stream;

    res &= inp.pool_dump->ne[0] == dims.n_dump;
    res &= inp.pool_dump->ne[1] == dims.n_tps;
    res &= inp.pool_dump->ne[2] == dims.n_stream;

    if (inp.pool_bias_f16) {
        res &= inp.pool_bias_f16->ne[0] == dims.n_pools;
        res &= inp.pool_bias_f16->ne[1] == dims.n_tps;
        res &= inp.pool_bias_f16->ne[2] == 1;
        res &= inp.pool_bias_f16->ne[3] == dims.n_stream;
    }

    res &= inp.sel_mask->ne[0] == dims.n_kv + (int64_t) inp.kpool*dims.n_dump;
    res &= inp.sel_mask->ne[1] == dims.n_tps;
    res &= inp.sel_mask->ne[2] == 1;
    res &= inp.sel_mask->ne[3] == dims.n_stream;

    res &= inp.cand_mask->ne[0] == dims.n_kv;
    res &= inp.cand_mask->ne[1] == dims.n_tps;
    res &= inp.cand_mask->ne[2] == 1;
    res &= inp.cand_mask->ne[3] == dims.n_stream;

    if (inp.mask_cells) {
        res &= inp.mask_cells->ne[0] == dims.n_kv;
        res &= inp.mask_cells->ne[2] == dims.n_ps;
        res &= inp.mask_cells->ne[3] == dims.n_stream;

        res &= inp.mask_rows->ne[1] == dims.n_tps;
        res &= inp.mask_rows->ne[2] == dims.n_stream;
    }

    res &= inp.pool_reps->ne[0] == dims.n_pools;
    res &= inp.pool_reps->ne[1] == dims.n_stream;

    res &= inp.rebuild == dims.rebuild;
    res &= (int64_t) inp.n_new_max == dims.n_new_max;

    // the sparse attention's n_kv_max is sized on it
    res &= inp.n_tail == dims.n_tail;
    if (inp.tail_cells) {
        res &= inp.tail_cells->ne[0] == std::max<int64_t>(1, dims.n_tail);
        res &= inp.tail_cells->ne[1] == dims.n_tps && inp.tail_cells->ne[2] == dims.n_stream;
    }

    res &= inp.new_pool_cells->ne[0] == (int64_t) inp.kpool*dims.n_new_max;
    res &= inp.new_pool_cells->ne[1] == dims.n_stream;

    res &= inp.new_pool_reps->ne[0] == dims.n_new_max*dims.n_stream;

    return res;
}

std::optional<graph_miss_reason> llm_graph_input_kpool::reuse_error(const llm_graph_params & params) {
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    mctx_attn = mctx_hyb->get_attn();
    mctx_idx  = mctx_hyb->get_idx();

    if (mctx_attn == nullptr || mctx_idx == nullptr) {
        return graph_miss_reason::input_binding;
    }

    draft = params.cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? mctx_hyb->get_mtp_index() : nullptr;

    // a unified pool's ubatch that can take a stream a sequence takes it, and one that no longer can leaves it
    std::vector<llama_seq_id> seqs;
    const bool shared_now = pool_cells != nullptr && shared_streams(mctx_attn, params.ubatch, params.cparams, params.model->hparams, kpool, seqs);
    if (shared_now != shared) return graph_miss_reason::kpool_streams;
    if (shared && seqs != resident_seqs) {
        // the bank holds every sequence's table and the streams' rows are this ubatch's (set_input): with as many
        // streams, the graph is another set's too
        if (!params.any_seqs || seqs.size() != resident_seqs.size()) return graph_miss_reason::kpool_streams;
        resident_seqs = seqs;
    }

    const auto dims = current_dims(mctx_attn, params.ubatch, params.cparams, params.model->hparams, kpool, shared);
    const bool reuse_selection = dims.scoring && !dims.rebuild && draft && draft->can_reuse(params.ubatch, dims.n_kv, kpool*dims.n_dump, kpool);
    if ((draft_top_k != nullptr) != reuse_selection) return graph_miss_reason::kpool_selection;
    if (!draft_rows.empty()) {
        if (draft_rows.size() != params.ubatch.n_tokens) return graph_miss_reason::kpool_selection;
        // one bank's rows are read by their slots, which set_input takes from the ubatch (draft_ids): the graph is then
        // another set's too, while every sequence's selection is in that bank
        const bool any_seqs = params.any_seqs && draft_ids != nullptr;
        for (uint32_t i = 0; i < params.ubatch.n_tokens; ++i) {
            const llama_seq_id seq = params.ubatch.seq_id[i][0];
            if (draft_rows[i] != draft->backend_row(seq)) return graph_miss_reason::kpool_selection;
            if (draft_seqs[i] != seq) {
                if (!any_seqs) return graph_miss_reason::kpool_selection;
                draft_seqs[i] = seq;
            }
        }
    }
    if (resident_table) {
        if (resident_seqs.empty()) {
            if (params.ubatch.n_seqs_unq != 1 || params.ubatch.seq_id_unq[0] != resident_seq) return graph_miss_reason::kpool_resident;
        } else if (!shared && (params.ubatch.n_seqs_unq != resident_seqs.size() ||
                !std::equal(resident_seqs.begin(), resident_seqs.end(), params.ubatch.seq_id_unq))) {
            return graph_miss_reason::kpool_resident;
        }
        auto & views = mctx_attn->get_kv()->get_kpool_views();
        views.begin();
        for (uint32_t s = 0; s < params.ubatch.n_seqs_unq; ++s) {
            const auto seq = params.ubatch.seq_id_unq[s];
            if (!views.serve(mctx_attn->get_kv()->get_cells(seq), seq, kpool, dims.n_kv, dims.n_pools)) return graph_miss_reason::kpool_view;
        }
    }
    sched = params.sched;

    if (!shapes_match(dims, *this)) {
        return graph_miss_reason::kpool_layout;
    }
    return {};
}

llm_graph_input_attn_kv_msa::llm_graph_input_attn_kv_msa(
        const llama_hparams & hparams,
        const llama_cparams & cparams,
        const llama_kv_cache_msa_context * mctx) :
    llm_graph_input_attn_kv(hparams, cparams, mctx->get_base()),
    mctx_msa(mctx) {
}

void llm_graph_input_attn_kv_msa::set_input(const llama_ubatch * ubatch) {
    llm_graph_input_attn_kv::set_input(ubatch);

    if (self_k_idxs_idx) {
        mctx_msa->get_idx()->set_input_k_idxs(self_k_idxs_idx, ubatch);
    }
}

bool llm_graph_input_attn_kv_msa::can_reuse(const llm_graph_params & params) {
    mctx_msa = static_cast<const llama_kv_cache_msa_context *>(params.mctx);

    // the parent class operates on the base cache context
    this->mctx = mctx_msa->get_base();
    this->sched = params.sched;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    if (self_k_idxs_idx) {
        res &= self_k_idxs_idx->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(self_attn_mask.raw, this->mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa::set_input(const llama_ubatch * ubatch) {
    mctx->get_mla()->set_input_k_idxs(self_k_idxs_mla, ubatch);

    // leave unallocated when the top-k layers use the indexer mask
    if (self_attn_mask_mla.raw->buffer) {
        mctx->get_mla()->set_input_attn_mask(self_attn_mask_mla, ubatch, cparams.causal_attn, sched);
    }

    mctx->get_lid()->set_input_k_idxs(self_k_idxs_lid, ubatch);

    mctx->get_lid()->set_input_attn_mask(self_attn_mask_lid, ubatch, cparams.causal_attn, sched);
}

bool llm_graph_input_attn_k_dsa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_context *>(params.mctx);
    sched = params.sched;

    return can_reuse_impl(params);
}

void llm_graph_input_attn_k_dsa::input_lost() {
    if (mctx) {
        if (mctx->get_mla() && mctx->get_mla()->get_kv()) {
            mctx->get_mla()->get_kv()->invalidate_delta_state();
        }
        if (mctx->get_lid() && mctx->get_lid()->get_kv()) {
            mctx->get_lid()->get_kv()->invalidate_delta_state();
        }
    }
}

bool llm_graph_input_attn_k_dsa::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs_mla->ne[0] == params.ubatch.n_tokens;
    res &= self_k_idxs_lid->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_kq_mask(self_attn_mask_mla.raw, mctx->get_mla(), params.ubatch, params.cparams);
    res &= can_reuse_kq_mask(self_attn_mask_lid.raw, mctx->get_lid(), params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa_iswa::set_input(const llama_ubatch * ubatch) {
    inp_dsa->set_input(ubatch);
    inp_swa->set_input(ubatch);
}

bool llm_graph_input_attn_k_dsa_iswa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx);

    inp_dsa->mctx  = mctx->get_dsa();
    inp_dsa->sched = params.sched;
    inp_swa->mctx  = mctx->get_swa();
    inp_swa->sched = params.sched;

    bool res = true;

    res &= inp_dsa->can_reuse_impl(params);
    res &= inp_swa->can_reuse_impl(params);

    return res;
}

void llm_graph_input_attn_k_dsa_iswa::input_lost() {
    inp_dsa->input_lost();
    inp_swa->input_lost();
}

void llm_graph_input_attn_kv_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
        if (self_v_idxs && self_v_idxs != self_k_idxs) {
            mctx->get_base()->set_input_v_idxs(self_v_idxs, ubatch);
        }
    }
    if (self_hot_k_idxs && self_hot_k_idxs->buffer && self_hot_v_idxs && self_hot_v_idxs->buffer) {
        mctx->get_base()->set_input_hot_idxs(self_hot_k_idxs, self_hot_v_idxs, ubatch);
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn, sched);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
        if (self_v_idxs_swa && self_v_idxs_swa != self_k_idxs_swa) {
            mctx->get_swa()->set_input_v_idxs(self_v_idxs_swa, ubatch);
        }
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn, sched);
}

std::optional<graph_miss_reason> llm_graph_input_attn_kv_iswa::reuse_error(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;
    this->sched = params.sched;

    std::optional<graph_miss_reason> first;
    const auto check = [&](std::optional<graph_miss_reason> error) {
        if (!first) { first = error; }
    };

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        if (!(self_k_idxs->ne[0] == params.ubatch.n_tokens)) { check(graph_miss_reason::kv_indices); }
    }
    if (!((self_hot_k_idxs != nullptr) == mctx->get_base()->has_kv_mixed())) { check(graph_miss_reason::kv_indices); }
    if (self_hot_k_idxs && self_hot_k_idxs->buffer) {
        if (!(self_hot_k_idxs->ne[0] == params.ubatch.n_tokens)) { check(graph_miss_reason::kv_indices); }
    }
    if (self_hot_v_idxs && self_hot_v_idxs->buffer) {
        if (!(self_hot_v_idxs->ne[0] == params.ubatch.n_tokens)) { check(graph_miss_reason::kv_indices); }
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        check(attn_mask_error(self_attn_mask, mctx->get_base(), params.ubatch, params.cparams, false));
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        if (!(self_k_idxs_swa->ne[0] == params.ubatch.n_tokens)) { check(graph_miss_reason::kv_indices); }
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        check(attn_mask_error(self_attn_mask_swa, mctx->get_swa(), params.ubatch, params.cparams, true));
    }

    return first;
}

void llm_graph_input_attn_kv_iswa::input_lost() {
    if (mctx) {
        if (mctx->get_base() && mctx->get_base()->get_kv()) {
            mctx->get_base()->get_kv()->invalidate_delta_state();
        }
        if (mctx->get_swa() && mctx->get_swa()->get_kv()) {
            mctx->get_swa()->get_kv()->invalidate_delta_state();
        }
    }
}

void llm_graph_input_attn_k_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn, sched);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn, sched);
}

bool llm_graph_input_attn_k_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;
    this->sched = params.sched;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        res &= can_reuse_kq_mask(self_attn_mask.raw, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        res &= can_reuse_kq_mask(self_attn_mask_swa.raw, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

void llm_graph_input_attn_k_iswa::input_lost() {
    if (mctx) {
        if (mctx->get_base() && mctx->get_base()->get_kv()) {
            mctx->get_base()->get_kv()->invalidate_delta_state();
        }
        if (mctx->get_swa() && mctx->get_swa()->get_kv()) {
            mctx->get_swa()->get_kv()->invalidate_delta_state();
        }
    }
}

static void dsv4_set_i64(ggml_tensor * dst, const std::vector<int64_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_i32(ggml_tensor * dst, const std::vector<int32_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_kq_mask(
        ggml_tensor * dst,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);
    GGML_ASSERT(dst->ne[0] == plan.n_kv);
    GGML_ASSERT(dst->ne[1] == (int64_t) n_tokens/n_stream);
    GGML_ASSERT(dst->ne[2] == 1);
    GGML_ASSERT(dst->ne[3] == n_stream);
    GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    if (dst->type == GGML_TYPE_F32) {
        float * data = (float *) dst->data;

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? 0.0f : -INFINITY;
            }
        }
    } else if (dst->type == GGML_TYPE_F16) {
        ggml_fp16_t * data = (ggml_fp16_t *) dst->data;
        const ggml_fp16_t fp16_ninf = llama_cast<ggml_fp16_t>(-INFINITY);
        const ggml_fp16_t fp16_zero = llama_cast<ggml_fp16_t>(0.0f);

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? fp16_zero : fp16_ninf;
            }
        }
    }
}

static ggml_tensor * dsv4_build_raw_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);

    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool dsv4_can_reuse_raw_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static std::string dsv4_plan_positions(const std::vector<int32_t> & values) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            ss << ", ";
        }
        ss << values[i];
    }
    ss << "]";
    return ss.str();
}

static bool dsv4_compress_debug() {
    static const bool debug = []() {
        const char * env = getenv("LLAMA_DSV4_COMPRESS_DEBUG");
        return env && atoi(env) > 0;
    }();

    return debug;
}

static void dsv4_set_comp_inputs(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        bool debug,
        uint32_t n_tokens,
        int64_t n_stream) {
    dsv4_set_i32(inp.state_pos, plan.state_pos);
    dsv4_set_i32(inp.state_persist_src_idxs, plan.state_persist_src_idxs);
    dsv4_set_i32(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs);
    dsv4_set_i32(inp.state_restore_src_idxs, plan.state_restore_src_idxs);
    dsv4_set_i32(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs);
    dsv4_set_i32(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs);
    dsv4_set_i32(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs);
    dsv4_set_i32(inp.state_read_idxs, plan.state_read_idxs);
    dsv4_set_i64(inp.state_write_idxs, plan.state_write_idxs);
    dsv4_set_i32(inp.state_write_pos, plan.state_write_pos);
    dsv4_set_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    if (debug || dsv4_compress_debug()) {
        LLAMA_LOG_INFO("%s: %s n_tokens=%u, n_stream=%d, state_persist_dst=%s, state_write_pos=%s\n",
                __func__, name, n_tokens, (int) n_stream,
                dsv4_plan_positions(plan.state_persist_dst_idxs).c_str(),
                dsv4_plan_positions(plan.state_write_pos).c_str());
    }
}

static bool dsv4_can_reuse_tensor_1d(ggml_tensor * t, int64_t ne0) {
    return (t == nullptr && ne0 == 0) || (t != nullptr && t->ne[0] == ne0);
}

static bool dsv4_can_reuse_kq_mask(
        ggml_tensor * t,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (plan.n_kv == 0) {
        return t == nullptr;
    }

    GGML_ASSERT(n_stream > 0);

    return t != nullptr &&
           t->ne[0] == plan.n_kv &&
           t->ne[1] == (int64_t) n_tokens/n_stream &&
           t->ne[2] == 1 &&
           t->ne[3] == n_stream;
}

static bool dsv4_can_reuse_comp_input(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    bool res = true;
    res &= dsv4_can_reuse_tensor_1d(inp.state_pos, plan.state_pos.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_src_idxs, plan.state_persist_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_src_idxs, plan.state_restore_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_read_idxs, plan.state_read_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_idxs, plan.state_write_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_pos, plan.state_write_pos.size());
    res &= dsv4_can_reuse_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    return res;
}

static ggml_tensor * dsv4_build_input_1d(
        ggml_context * ctx,
        ggml_type type,
        int64_t ne0,
        const std::string & name) {
    if (ne0 == 0) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor_1d(ctx, type, ne0);
    ggml_set_input(res);
    ggml_set_name(res, name.c_str());

    return res;
}

static void dsv4_build_comp_inputs(
        ggml_context * ctx,
        llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        const llama_cparams & cparams,
        int64_t n_stream) {
    inp.state_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_pos.size(), std::string("dsv4_") + name + "_state_pos");
    inp.state_persist_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_src_idxs.size(), std::string("dsv4_") + name + "_state_persist_src_idxs");
    inp.state_persist_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_dst_idxs.size(), std::string("dsv4_") + name + "_state_persist_dst_idxs");
    inp.state_restore_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_src_idxs.size(), std::string("dsv4_") + name + "_state_restore_src_idxs");
    inp.state_restore_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_dst_idxs.size(), std::string("dsv4_") + name + "_state_restore_dst_idxs");
    inp.state_snapshot_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_src_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_src_idxs");
    inp.state_snapshot_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_dst_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_dst_idxs");
    inp.state_read_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_read_idxs.size(), std::string("dsv4_") + name + "_state_read_idxs");
    inp.state_write_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I64, plan.state_write_idxs.size(), std::string("dsv4_") + name + "_state_write_idxs");
    inp.state_write_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_write_pos.size(), std::string("dsv4_") + name + "_state_write_pos");

    if (plan.n_kv > 0) {
        const int64_t n_tokens = (int64_t) plan.n_visible.size();

        GGML_ASSERT(n_stream > 0);
        GGML_ASSERT(n_tokens%n_stream == 0);

        inp.kq_mask = ggml_new_tensor_4d(ctx, (strcmp(name, "lid") == 0 || cparams.flash_attn) ? GGML_TYPE_F16 : GGML_TYPE_F32, plan.n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp.kq_mask);
        ggml_set_name(inp.kq_mask, (std::string("dsv4_") + name + "_kq_mask").c_str());
    }
}

void llm_graph_input_dsv4_raw::set_input(const llama_ubatch * ubatch) {
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs);
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }
}

void llm_graph_input_dsv4::set_input(const llama_ubatch * ubatch) {
    const auto & plan_csa = mctx->get_csa_plan(*ubatch);
    const auto & plan_hca = mctx->get_hca_plan(*ubatch);
    const auto & plan_lid = mctx->get_lid_plan(*ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    inp_raw->mctx = mctx->get_raw();
    inp_raw->set_input(ubatch);

    dsv4_set_comp_inputs(inp_csa, plan_csa, "csa", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_hca, plan_hca, "hca", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_lid, plan_lid, "lid", debug > 0, ubatch->n_tokens, n_stream);
}

bool llm_graph_input_dsv4::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    this->mctx = mctx;
    inp_raw->mctx = mctx->get_raw();

    bool res = true;

    const auto & plan_csa = mctx->get_csa_plan(params.ubatch);
    const auto & plan_hca = mctx->get_hca_plan(params.ubatch);
    const auto & plan_lid = mctx->get_lid_plan(params.ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    const auto * raw_ctx = mctx->get_raw();
    inp_raw->mctx = raw_ctx;

    if (inp_raw->self_k_idxs && inp_raw->self_k_idxs->buffer) {
        res &= inp_raw->self_k_idxs->ne[0] == raw_ctx->get_n_write();
    }
    if (inp_raw->self_attn_mask.raw && inp_raw->self_attn_mask.raw->buffer) {
        res &= dsv4_can_reuse_raw_kq_mask(inp_raw->self_attn_mask.raw, raw_ctx, params.ubatch, n_stream);
    }

    res &= dsv4_can_reuse_comp_input(inp_csa, plan_csa, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_hca, plan_hca, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_lid, plan_lid, params.ubatch.n_tokens, n_stream);

    return res;
}

void llm_graph_input_attn_cross::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(cross_attn_mask.raw);

    const int64_t n_enc    = cross_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(cross_attn_mask.raw->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    const auto fill_mask = [&](auto * data) {
        using T = std::remove_reference_t<decltype(*data)>;
        for (int i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first");
            for (int j = 0; j < n_enc; ++j) {
                float f = -INFINITY;

                for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                    const llama_seq_id seq_id = ubatch->seq_id[i][s];

                    if (cross->seq_ids_enc[j].find(seq_id) != cross->seq_ids_enc[j].end()) {
                        f = 0.0f;
                    }
                }

                data[i*n_enc + j] = llama_cast<T>(f);
            }
        }
    };

    if (cross_attn_mask.raw->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) cross_attn_mask.raw->data);
    } else {
        fill_mask((float *) cross_attn_mask.raw->data);
    }
}

void llm_graph_input_mem_hybrid::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
    mctx->get_attn()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);

    // kv_rows and the mask stay unallocated if all attention layers have their own (e.g. qwen4exp QSA)
    mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn, sched);

    inp_rs->set_input_rs(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;
    this->sched = params.sched;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->can_reuse_rs(mctx->get_recr(), params);

    return res;
}

void llm_graph_input_mem_hybrid::input_lost() {
    if (mctx && mctx->get_attn() && mctx->get_attn()->get_kv()) {
        mctx->get_attn()->get_kv()->invalidate_delta_state();
    }
}

// TODO: Hybrid input classes are a bit redundant.
// Instead of creating a hybrid input, the graph can simply create 2 separate inputs.
// Refactoring is required in the future.
void llm_graph_input_mem_hybrid_k::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);

    // unallocated when no layer reads it: the pooled indexer's sparse attention leaves it out (build_attn_sparse)
    if (inp_attn->self_attn_mask.raw->buffer) {
        mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn, sched);
    }

    inp_rs->set_input_rs(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;
    this->sched = params.sched;

    const bool ok_idxs = inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;

    const bool ok_mask = can_reuse_kq_mask(inp_attn->self_attn_mask.raw, mctx->get_attn(), params.ubatch, params.cparams);

    const bool ok_rs = inp_rs->can_reuse_rs(mctx->get_recr(), params);

    if (debug > 1) {
        LLAMA_LOG_DEBUG("%s: k_idxs=%d kq_mask=%d rs=%d (head %u vs %u, rs_z %d vs %d)\n", __func__,
                ok_idxs, ok_mask, ok_rs,
                inp_rs->head, mctx->get_recr()->get_head(),
                inp_rs->rs_z, mctx->get_recr()->get_rs_z());
    }

    return ok_idxs && ok_mask && ok_rs;
}

void llm_graph_input_mem_hybrid_k::input_lost() {
    if (mctx && mctx->get_attn() && mctx->get_attn()->get_kv()) {
        mctx->get_attn()->get_kv()->invalidate_delta_state();
    }
}

void llm_graph_input_mem_hybrid_iswa::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    const auto fill_mask = [&](int i, const llama_kv_cache_context * cache, const llm_attn_mask & mask) {
        if (!mask.raw || !mask.raw->buffer) { return; }
        if (!needs_mask[i].has_value()) {
            needs_mask[i] = !ggml_backend_sched_skip_unused_input(sched, mask.raw);
        }
        if (*needs_mask[i]) {
            cache->set_input_attn_mask(mask, ubatch, cparams.causal_attn, sched);
        }
    };

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }
    if (inp_attn->self_hot_k_idxs && inp_attn->self_hot_k_idxs->buffer &&
            inp_attn->self_hot_v_idxs && inp_attn->self_hot_v_idxs->buffer) {
        attn_ctx->get_base()->set_input_hot_idxs(inp_attn->self_hot_k_idxs, inp_attn->self_hot_v_idxs, ubatch);
    }

    fill_mask(0, attn_ctx->get_base(), inp_attn->self_attn_mask);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    fill_mask(1, attn_ctx->get_swa(), inp_attn->self_attn_mask_swa);

    inp_rs->set_input_rs(mctx->get_recr(), ubatch);
}

std::optional<graph_miss_reason> llm_graph_input_mem_hybrid_iswa::reuse_error(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;
    this->sched = params.sched;

    std::optional<graph_miss_reason> first;
    const auto check = [&](std::optional<graph_miss_reason> error) {
        if (!first) { first = error; }
    };

    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        if (!(inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens)) { check(graph_miss_reason::kv_indices); }
    }
    if (!((inp_attn->self_hot_k_idxs != nullptr) == attn_ctx->get_base()->has_kv_mixed())) { check(graph_miss_reason::kv_indices); }
    if (inp_attn->self_hot_k_idxs && inp_attn->self_hot_k_idxs->buffer) {
        if (!(inp_attn->self_hot_k_idxs->ne[0] == params.ubatch.n_tokens)) { check(graph_miss_reason::kv_indices); }
    }
    if (inp_attn->self_hot_v_idxs && inp_attn->self_hot_v_idxs->buffer) {
        if (!(inp_attn->self_hot_v_idxs->ne[0] == params.ubatch.n_tokens)) { check(graph_miss_reason::kv_indices); }
    }

    if (auto * raw = inp_attn->self_attn_mask.raw; raw && raw->buffer && needs_mask[0].value_or(true)) {
        check(kq_mask_error(raw, attn_ctx->get_base(), params.ubatch, params.cparams, false));
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        if (!(inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens)) { check(graph_miss_reason::kv_indices); }
    }

    if (auto * raw = inp_attn->self_attn_mask_swa.raw; raw && raw->buffer && needs_mask[1].value_or(true)) {
        check(kq_mask_error(raw, attn_ctx->get_swa(), params.ubatch, params.cparams, true));
    }

    check(inp_rs->reuse_error_rs(mctx->get_recr(), params));

    return first;
}

void llm_graph_input_mem_hybrid_iswa::input_lost() {
    if (mctx && mctx->get_attn()) {
        const auto * attn_ctx = mctx->get_attn();
        if (attn_ctx->get_base() && attn_ctx->get_base()->get_kv()) {
            attn_ctx->get_base()->get_kv()->invalidate_delta_state();
        }
        if (attn_ctx->get_swa() && attn_ctx->get_swa()->get_kv()) {
            attn_ctx->get_swa()->get_kv()->invalidate_delta_state();
        }
    }
}

void llm_graph_input_sampling::set_input(const llama_ubatch * ubatch) {
    // set the inputs only for the active samplers in the current ubatch
    std::unordered_set<llama_seq_id> active_samplers;
    for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
        if (ubatch->output[i]) {
            llama_seq_id seq_id = ubatch->seq_id[i][0];
            active_samplers.insert(seq_id);
        }
    }

    for (auto seq_id : active_samplers) {
        if (samplers.find(seq_id) == samplers.end()) {
            continue;
        }

        auto & sampler = samplers[seq_id];

        // the sequence's tokens in this ubatch and its output rows: the penalties of each row of an MTP verify batch
        // count the drafts before it (llama_sampler_backend_set_batch)
        std::vector<llama_token> tokens;
        std::vector<int8_t>      output;
        for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
            if (ubatch->seq_id[i][0] != seq_id) {
                continue;
            }
            if (ubatch->token) {
                tokens.push_back(ubatch->token[i]);
            }
            output.push_back(ubatch->output[i] ? 1 : 0);
        }
        llama_sampler_backend_set_batch(sampler, ubatch->token ? tokens.data() : nullptr, output.data(), (int32_t) output.size());

        input_setters.at(seq_id)();
    }
}

bool llm_graph_input_sampling::can_reuse(const llm_graph_params & params) {
    if (samplers.size() != params.samplers.size()) {
        return false;
    }

    for (const auto & [seq_id, sampler] : params.samplers) {
        if (samplers[seq_id] != sampler) {
            return false;
        }
    }

    return true;
}

//
// llm_graph_result
//

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();

    const char * LLAMA_GRAPH_RESULT_DEBUG = getenv("LLAMA_GRAPH_RESULT_DEBUG");
    debug = LLAMA_GRAPH_RESULT_DEBUG ? atoi(LLAMA_GRAPH_RESULT_DEBUG) : 0;
}

int64_t llm_graph_result::get_max_nodes() const {
    return max_nodes;
}

void llm_graph_result::set_max_nodes(int64_t max_nodes) {
    this->max_nodes = max_nodes;
}

void llm_graph_result::reset() {
    t_inp_tokens  = nullptr;
    t_inp_embd    = nullptr;
    t_logits      = nullptr;
    t_cand        = nullptr;
    t_draft_draw  = nullptr;
    t_logits_draft = nullptr;
    t_embd        = nullptr;
    t_embd_pooled = nullptr;
    t_h_nextn     = nullptr;
    inkling_mask[0] = inkling_mask[1] = -1;
    t_mtp_index   = nullptr;

    t_layer_inp.resize(LLAMA_MAX_LAYERS + 1);
    std::fill(t_layer_inp.begin(), t_layer_inp.end(), nullptr);

    t_lens.clear();
    t_lens_rows_selected.clear();
    t_lens_prev.clear();
    t_lens_attn.clear();
    t_lens_ffn.clear();

    t_sampled.clear();
    t_sampled_probs.clear();
    t_sampled_logits.clear();
    t_candidates.clear();
    t_sampling_all.clear();
    t_moe_ids.clear();

    params = {};

    inputs.clear();
    fused_nodes.clear();
    hdmd_inputs.clear();

    // The buffer holds max_nodes tensors and their graph, whatever the graph built in it. A std::vector wrote zeros
    // over all of it when the result was made: 66 MiB for the 163,840 nodes a GLM-5.3 Flash context reserves at a
    // batch of 1,024 (132 MiB at 2,048), of which a graph of 5,900 nodes uses 2.4. Every kept graph has a result
    // (128 a context in the serving profile), so a server held 13 GiB of resident memory it never read: 24.5 GiB
    // against 11.0 on the fixture at 23 sessions (Nov 12, 2026). The run was not shorter for it (0.3 to 0.4 s in
    // 42 to 44, inside the noise). Nothing reads the buffer before writing it: every rebuild already starts from
    // the last graph's bytes.
    const size_t meta_size = ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    if (buf_compute_meta_size != meta_size) {
        buf_compute_meta.reset(new uint8_t[meta_size]);
        buf_compute_meta_size = meta_size;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta_size,
        /*.mem_buffer =*/ buf_compute_meta.get(),
        /*.no_alloc   =*/ true,
    };

    ctx_compute.reset(ggml_init(params));

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

void llm_graph_result::set_inputs(const llama_ubatch * ubatch, ggml_backend_sched_t sched) {
    scoped_input_sched guard(sched);
    for (auto & input : inputs) {
        input->set_input(ubatch);
    }
}

void llm_graph_result::inputs_lost() {
    for (auto & input : inputs) {
        input->input_lost();
    }
}

void llm_graph_result::set_outputs(const llm_graph_params & params) {
    if (t_logits != nullptr) {
        ggml_set_output(t_logits);
    }
    if (t_draft_draw != nullptr) {
        ggml_set_output(t_draft_draw);
    }
    if (t_embd != nullptr) {
        ggml_set_output(t_embd);
    }
    if (t_embd_pooled != nullptr) {
        ggml_set_output(t_embd_pooled);
    }
    if (t_h_nextn != nullptr) {
        ggml_set_output(t_h_nextn);
    }
    if (t_mtp_index != nullptr) {
        ggml_set_output(t_mtp_index);
    }
    {
        const auto & embeddings_layer_inp = params.cparams.embeddings_layer_inp;
        for (size_t il = 0; il < embeddings_layer_inp.size() && !params.cparams.embeddings_layer_inp_dev; ++il) {
            if (embeddings_layer_inp[il]) {
                GGML_ASSERT(t_layer_inp[il] != nullptr && "layer input tensor is null");
                ggml_set_output(t_layer_inp[il]);
            }
        }
    }
    for (auto * tensor : t_lens) {
        ggml_set_output(tensor);
    }
    for (const auto * channel : { &t_lens_prev, &t_lens_attn, &t_lens_ffn }) {
        for (auto * tensor : *channel) {
            ggml_set_output(tensor);
        }
    }
    for (auto * tensor : t_sampled) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
    for (auto * tensor : t_sampled_probs) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
    for (auto * tensor : t_sampled_logits) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
    for (auto * tensor : t_candidates) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
    // the chains are read on the host after compute, so keep every one alive
    for (auto * tensor : t_sampling_all) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
}

const char * graph_miss_reason_name(graph_miss_reason reason) {
    static constexpr const char * names[] = {
        "no_shape",
        "ineligible",
        "reuse_disabled",
        "ubatch_shape",
        "input_kind",
        "sequence_lifetime",
        "sequence_ids",
        "output_count",
        "device_count",
        "device_row_ownership",
        "sampler_identity",
        "sampler_batch_lifetime",
        "sampler_output_ownership",
        "nextn_layer",
        "nextn_store",
        "loop_passes",
        "context_parameters",
        "feature_dst",
        "feature_src",
        "nextn_dst",
        "nextn_src",
        "model_bindings",
        "input_binding",
        "kv_indices",
        "kv_extent_base",
        "kv_extent_swa",
        "mask_layout",
        "recurrent_extent",
        "recurrent_head",
        "recurrent_zero",
        "position_layout",
        "position_planes",
        "inkling_mask_kind",
        "kv_runs",
        "prune_layout",
        "tau_mode",
        "draft_output_layout",
        "kpool_streams",
        "kpool_selection",
        "kpool_resident",
        "kpool_view",
        "kpool_layout",
    };
    static_assert(sizeof(names)/sizeof(names[0]) == size_t(graph_miss_reason::count));
    return names[size_t(reason)];
}

std::optional<graph_miss_reason> llm_graph_result::reuse_error(const llm_graph_params & params) {
    if (const auto error = this->params.reuse_error(params)) {
        return error;
    }

    std::optional<graph_miss_reason> first;
    int input_idx = 0;
    for (auto & input : inputs) {
        const auto error = input->reuse_error(params);
        if (!first) {
            first = error;
        }
        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: input %d can_reuse = %d\n", __func__, input_idx, !error);
        }
        input_idx++;
    }
    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: can reuse graph = %d\n", __func__, !first);
    }
    return first;
}

bool llm_graph_params::is_chunked_inkling_draft_feed(
        const llama_model & model, const llama_cparams & cparams, uint32_t n_outputs, bool has_features) {
    return n_outputs == 0 && has_features && cparams.kv_unified && cparams.n_seq_devices == 1 &&
           llama_model_is_inkling_draft(model);
}

bool llm_graph_params::is_chunked_inkling_draft_feed() const {
    // The feed does not attend: its KQ masks are sized by n_seqs_unq via get_n_kv_slices but never allocated.
    // If the feed starts attending, put n_seqs_unq back in the reuse key.
    return !ubatch.equal_seqs() && gtype != LLM_GRAPH_TYPE_ENCODER && model &&
        is_chunked_inkling_draft_feed(*model, cparams, n_outputs, ubatch.embd || ubatch.embd_row);
}

bool llm_graph_result::same_shape(const llm_graph_params & other) const {
    const auto & built = params.ubatch;
    const auto & ubatch = other.ubatch;
    if (built.n_tokens != ubatch.n_tokens || built.n_seq_tokens != ubatch.n_seq_tokens || built.n_seqs != ubatch.n_seqs ||
            built.equal_seqs() != ubatch.equal_seqs() || params.n_outputs != other.n_outputs) {
        return false;
    }
    const bool feed = other.is_chunked_inkling_draft_feed();
    return feed == params.is_chunked_inkling_draft_feed() && (feed || built.n_seqs_unq == ubatch.n_seqs_unq);
}

llm_graph_input_i * llm_graph_result::add_input(llm_graph_input_ptr input) {
    inputs.emplace_back(std::move(input));
    return inputs.back().get();
}

void llm_graph_result::add_fused_node(llm_graph_fused_node result) {
    fused_nodes.push_back(result);
}

ggml_tensor * llm_graph_result::get_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot) const {
    const auto it = hdmd_inputs.find({ cur, rot });
    return it == hdmd_inputs.end() ? nullptr : it->second;
}

void llm_graph_result::set_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot, ggml_tensor * res) {
    hdmd_inputs[{ cur, rot }] = res;
}

void llm_graph_result::set_params(const llm_graph_params & params) {
    this->params = params;
}

//
// llm_graph_context
//

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    model            (*params.model),
    hparams          (model.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    prec_policy      (model.prec_policy),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer()),
    n_layer_nextn    (hparams.n_layer_nextn),
    n_rot            (hparams.n_rot()),
    n_ctx            (cparams.n_ctx),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k()),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v()),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (hparams.n_expert_used()),
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    norm_eps         (hparams.f_norm_eps),
    norm_rms_eps     (hparams.f_norm_rms_eps),
    n_tokens         (ubatch.n_tokens),
    n_outputs        (params.n_outputs),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    pooling_type     (cparams.pooling_type),
    rope_type        (hparams.rope_type),
    sched            (params.sched),
    backend_cpu      (params.backend_cpu),
    cvec             (params.cvec),
    loras            (params.loras),
    mctx             (params.mctx),
    cross            (params.cross),
    moe_cache        (params.moe_cache),
    hdmd             (model.hdmd.rot.empty() ? nullptr : &model.hdmd),
    layer_inp_dev    (params.layer_inp_dev),
    layer_inp_src    (params.layer_inp_src),
    h_nextn_dev      (params.h_nextn_dev),
    h_nextn_src      (params.h_nextn_src),
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    nextn            (params.nextn),
    candidates_first_nan (params.candidates_first_nan),
    candidates_sample    (params.candidates_sample),
    reject_width         (params.reject_width),
    cand_draw            (params.cand_draw),
    cand_skip            (params.cand_skip),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
        res->set_params(params);
    }

void llm_graph_context::cb(ggml_tensor * cur, const char * name, int il) const {
    if (cb_func) {
        cb_func(ubatch, cur, name, il);
    }
}



ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    return cvec->apply_to(ctx0, cur, il);
}

void llm_graph_context::lens_record(ggml_tensor * l_out, int il, ggml_tensor * inp_out_ids, bool rows_selected,
                                    ggml_tensor * prev, ggml_tensor * attn, ggml_tensor * ffn) const {
    const auto & layers = cparams.lens_layers;
    if (layers.empty()) {
        return;
    }
    if (res->t_lens.empty()) {
        res->t_lens.assign(layers.size(), nullptr);
        res->t_lens_rows_selected.assign(layers.size(), 0);
        if (cparams.lens_channels) {
            res->t_lens_prev.assign(layers.size(), nullptr);
            res->t_lens_attn.assign(layers.size(), nullptr);
            res->t_lens_ffn.assign(layers.size(), nullptr);
        }
    }
    // the output rows, taken now so the full-ubatch tensor has no consumer past this layer. The
    // get_rows node is expanded into the graph HERE: lens_build's expansion at the end of the graph
    // would place it after every later layer and the full tensor would stay live until then.
    const int64_t cap = cparams.n_lens_rows();
    auto select_rows = [&](ggml_tensor * cur) {
        if (inp_out_ids && !rows_selected) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            ggml_build_forward_expand(gf, cur);
        }
        if (cur->ne[1] > cap) {
            cur = ggml_view_2d(ctx0, cur, cur->ne[0], cap, cur->nb[1], 0);
        }
        return cur;
    };
    for (size_t k = 0; k < layers.size(); ++k) {
        if (layers[k] == il) {
            // the model's last layer is re-aliased to the served logits by lens_build; its selected
            // rows only feed the channels' shared rms there
            res->t_lens[k] = select_rows(l_out);
            res->t_lens_rows_selected[k] = (rows_selected || inp_out_ids) ? 1 : 0;
            if (cparams.lens_channels) {
                res->t_lens_prev[k] = select_rows(prev);
                res->t_lens_attn[k] = select_rows(attn);
                res->t_lens_ffn[k]  = select_rows(ffn);
            }
        }
    }
}

void llm_graph_context::lens_build(ggml_tensor * inp_out_ids, ggml_tensor * output_norm, ggml_tensor * output, ggml_tensor * output_s) const {
    if (res->t_lens.empty()) {
        return;
    }
    // capacity: the host buffer holds n_lens_rows() rows per lens entry (llama_context::output_reserve:
    // the sampled row plus the drafted rows of a verify batch, per sequence); a larger ubatch still
    // builds the lens on its first rows, so the graph topology never depends on the output count
    // and the worst-case reservation contains the lens
    const int64_t cap = cparams.n_lens_rows();
    // the model's last layer IS the served logits: that entry aliases res->t_logits, so its rows are
    // the served rows byte for byte. Computing it again through the stacked matmul below would go
    // through a different kernel path (other column count) and drift from the served row at near-ties,
    // which the capture contract forbids (the final layer's top-k equals "served").
    const int32_t last_layer = (int32_t) hparams.n_layer() - 1;
    const bool channels = cparams.lens_channels;
    // the output rows of a recorded tensor, capped at the lens capacity
    auto select_rows = [&](ggml_tensor * cur, bool rows_selected) {
        if (inp_out_ids && !rows_selected) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
        if (cur->ne[1] > cap) {
            cur = ggml_view_2d(ctx0, cur, cur->ne[0], cap, cur->nb[1], 0);
        }
        return cur;
    };
    // every row block that goes through the head, normed, stacked along dim 1: ONE lm_head matmul
    // reads the output weight once for all lens layers and channels
    std::vector<ggml_tensor *> normed;
    struct block { size_t k; int channel; };
    std::vector<block> stacked;
    for (size_t k = 0; k < res->t_lens.size(); ++k) {
        ggml_tensor * rec = res->t_lens[k];
        GGML_ASSERT(rec != nullptr && "lens layer was never recorded by the model graph");
        const bool rows_selected = res->t_lens_rows_selected[k] != 0;
        ggml_tensor * out = nullptr; // the selected output rows, once something needs them
        if (cparams.lens_layers[k] == last_layer) {
            GGML_ASSERT(res->t_logits != nullptr && "lens_build runs after the model set its logits");
            res->t_lens[k] = res->t_logits;
        } else {
            out = select_rows(rec, rows_selected);
            normed.push_back(build_norm(out, output_norm, nullptr, LLM_NORM_RMS, -1));
            stacked.push_back({k, 0});
        }
        if (!channels) {
            continue;
        }
        if (out == nullptr) {
            out = select_rows(rec, rows_selected);
        }
        ggml_tensor * parts[3] = { res->t_lens_prev[k], res->t_lens_attn[k], res->t_lens_ffn[k] };
        GGML_ASSERT(parts[0] && parts[1] && parts[2] && "lens channels need a model graph that records the block's input and contributions");
        // the shared scale is the block OUTPUT's rms (the same 1/sqrt(mean(x^2) + eps) the norm applies
        // to it), so the three channels are that normed row split by linearity: out/r == prev/r + attn/r
        // + ffn/r, each then scaled by the same norm weight, each then through the same head
        ggml_tensor * rms = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, out)), 1.0f, hparams.f_norm_rms_eps));
        cb(rms, "lens_rms", cparams.lens_layers[k]);
        for (int c = 0; c < 3; ++c) {
            ggml_tensor * cur = select_rows(parts[c], rows_selected);
            cur = ggml_mul(ctx0, ggml_div(ctx0, cur, rms), output_norm);
            normed.push_back(cur);
            stacked.push_back({k, c + 1});
        }
    }
    if (normed.empty()) {
        return;
    }
    ggml_tensor * stack = normed[0];
    for (size_t b = 1; b < normed.size(); ++b) {
        stack = ggml_concat(ctx0, stack, normed[b], 1);
    }
    ggml_tensor * logits = build_lora_mm(output, stack, output_s);
    cb(logits, "lens_output", -1);
    ggml_build_forward_expand(gf, logits);

    const int64_t rows = normed[0]->ne[1];
    for (size_t b = 0; b < stacked.size(); ++b) {
        const size_t k = stacked[b].k;
        ggml_tensor * cur = ggml_view_2d(ctx0, logits, logits->ne[0], rows, logits->nb[1], b * rows * logits->nb[1]);
        cb(cur, "lens_output", cparams.lens_layers[k]);
        ggml_build_forward_expand(gf, cur);
        switch (stacked[b].channel) {
            case 1:  res->t_lens_prev[k] = cur; break;
            case 2:  res->t_lens_attn[k] = cur; break;
            case 3:  res->t_lens_ffn[k]  = cur; break;
            default: res->t_lens[k]      = cur; break;
        }
    }
}

ggml_tensor * llm_graph_context::build_hadamard_input(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    if (!hdmd) {
        return cur;
    }
    const auto it = hdmd->rot.find(w);
    if (it == hdmd->rot.end()) {
        return cur;
    }
    const auto & t = it->second;
    if (ggml_tensor * x = res->get_hdmd_input(cur, t.rot)) {
        return x;
    }
    ggml_tensor * x = cur;
    if (t.perm_rep > 1) {
        // tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order
        x = ggml_is_contiguous(x) ? x : ggml_cont(ctx0, x);
        const int64_t ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
        x = ggml_reshape_4d(ctx0, x, t.perm_hd, t.perm_nk, t.perm_rep, ne1*ne2*ne3);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3));
        x = ggml_reshape_4d(ctx0, x, t.perm_hd*t.perm_nk*t.perm_rep, ne1, ne2, ne3);
    }
    if (t.signs) {
        x = ggml_mul(ctx0, x, t.signs);
    }
    x = llama_mul_mat_hadamard(ctx0, x, t.rot);
    res->set_hdmd_input(cur, t.rot, x);
    return x;
}

static ggml_tensor * build_rope_impl(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * pos, const llama_hparams & hparams, const llama_rope_params & rp) {
    if (rp.n_rot == 0) {
        return cur;
    }

    if (rp.type & GGML_ROPE_TYPE_MROPE) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        return ggml_rope_multi(ctx, cur, pos, rp.factors,
                rp.n_rot, sections, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    return ggml_rope_ext(ctx, cur, pos, rp.factors,
            rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
}

ggml_tensor * llm_graph_context::build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    return build_rope_impl(ctx0, cur, pos, hparams, model.get_rope_params(cparams, il));
}

ggml_tensor * llm_graph_context::build_rope_indexer(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    const llama_rope_params rp = model.get_rope_params_indexer(cparams, il);

    ggml_tensor * res = build_rope_impl(ctx0, cur, pos, hparams, rp);

    return rp.n_rot > 0 && rp.n_offs > 0 ? ggml_rope_set_offset(res, rp.n_offs) : res;
}

ggml_tensor * llm_graph_context::build_lora_mm(
          ggml_tensor * w,
          ggml_tensor * cur,
          ggml_tensor * w_s) const {
    // a Hadamard-folded weight reads the transformed input; a LoRA delta lives in the primal basis and reads `cur`
    ggml_tensor * cur_mm = build_hadamard_input(w, cur);

    ggml_tensor * res = ggml_mul_mat(ctx0, w, cur_mm);

    prec_policy.apply(res);

    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    if (w_s) {
        res = ggml_mul(ctx0, res, w_s);
    }

    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float adapter_scale = lora.second;
        const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

        ggml_tensor * ab_cur = ggml_mul_mat(
                ctx0, lw->b,
                ggml_mul_mat(ctx0, lw->a, cur)
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

llm_graph_amax_src1 llm_graph_context::build_amax_src1_f16(
          ggml_tensor * cur) const {
    llm_graph_amax_src1 result = {
        /*.res     =*/ cur,
        /*.scale_s =*/ nullptr,
    };

    const int64_t n_embd = cur->ne[0];

    // amax = max|cur| along the rows for each [expert, token] -> [1, n_expert, n_tokens]
    ggml_tensor * ab = ggml_abs(ctx0, cur);
    ggml_tensor * amax = ggml_pool_1d(ctx0, ab, GGML_OP_POOL_MAX, n_embd, n_embd, 0);

    // ref: https://github.com/ggml-org/llama.cpp/pull/26223
    constexpr float k_log2_e = 1.4426950408889634f; // 1 / ln(2)
    constexpr float k_ln_2   = 0.6931471805599453f;

    ggml_tensor * e;
    // note: this can technically be:
    // e = ggml_scale(ctx0, amax, 1.0f/32768.0f);
    // but we leave x32 headroom for the F16 sums of 32 values in Q8 activation blocks
    e = ggml_scale(ctx0, amax, 1.0f/1024.0f);
    e = ggml_log  (ctx0, e);
    e = ggml_scale(ctx0, e, k_log2_e);
    e = ggml_ceil (ctx0, e);
    e = ggml_clamp(ctx0, e, 0.0f, 127.0f);
    e = ggml_scale(ctx0, e, k_ln_2);
    e = ggml_exp  (ctx0, e);

    result = {
        /*.res     =*/ ggml_div(ctx0, cur, e),
        /*.scale_s =*/ e,
    };

    return result;
}

ggml_tensor * llm_graph_context::build_lora_mm_id(
          ggml_tensor * w,   // ggml_tensor * as
          ggml_tensor * cur, // ggml_tensor * b
          ggml_tensor * ids,
          ggml_tensor * w_s,
          ggml_tensor * slots,
                 bool   cached) const {
    // as in build_lora_mm: the folded weight reads the transformed input, the LoRA delta reads `cur`
    ggml_tensor * cur_mm = build_hadamard_input(w, cur);

    // the experts in the MoE cache are selected by their slots
    ggml_tensor * res = slots == nullptr ?
        ggml_mul_mat_id(ctx0, w, cur_mm, ids) :
        ggml_mul_mat_id(ctx0, cached ? moe_cache->get_experts(w) : w, cur_mm, slots);

    prec_policy.apply(res);

    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    if (w_s) {
        const int64_t n_expert = w_s->ne[0];
        const int64_t n_tokens = cur->ne[2];
        ggml_tensor * s = ggml_reshape_3d(ctx0, w_s, 1, n_expert, 1);
        s = ggml_repeat_4d(ctx0, s, 1, n_expert, n_tokens, 1);
        s = ggml_get_rows(ctx0, s, ids);
        res = ggml_mul(ctx0, res, s);
    }
    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float alpha = lora.first->alpha;
        const float rank  = (float) lw->b->ne[0];
        const float scale = alpha ? lora.second * alpha / rank : lora.second;

        ggml_tensor * ab_cur = ggml_mul_mat_id(
                ctx0, lw->b,
                ggml_mul_mat_id(ctx0, lw->a, cur, ids),
                ids
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_cont(ggml_tensor * x) const {
    static const bool legacy = ggml_env_switch("LLAMA_CONT_COPY_LEGACY");
    if (legacy || !ggml_is_contiguous(x)) {
        return ggml_cont(ctx0, x);
    }
    return ggml_reshape_4d(ctx0, x, x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
}

ggml_tensor * llm_graph_context::build_norm(
         ggml_tensor * cur,
         ggml_tensor * mw,
         ggml_tensor * mb,
       llm_norm_type   type,
                 int   il) const {
    switch (type) {
        case LLM_NORM:       cur = ggml_norm    (ctx0, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS:   cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps); break;
        case LLM_NORM_GROUP:
            {
                cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]);
                cur = ggml_group_norm(ctx0, cur, hparams.n_norm_groups, hparams.f_norm_group_eps);
                cur = ggml_reshape_2d(ctx0, cur, cur->ne[0],    cur->ne[2]);
            } break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
    }

    return cur;
}


llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const {
    return build_qkv(layer, cur,
            n_embd_head, n_head,
            n_embd_head, n_head_kv,
            n_embd_head, n_head_kv,
            il);
}

llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape) const {
    const int64_t n_embd_q = n_embd_head_q * n_head_q;
    const int64_t n_embd_k = n_embd_head_k * n_head_k;

    ggml_tensor * Qcur, * Kcur, * Vcur;

    if (layer.wqkv) {
        // fused QKV path
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur, layer.wqkv_s);
        cb(qkv, "wqkv", il);
        if (layer.wqkv_b) {
            qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
            cb(qkv, "wqkv_b", il);
        } else if (layer.wq_b && layer.wk_b && layer.wv_b) {
            // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
            ggml_tensor * qkv_b = ggml_concat(ctx0, ggml_concat(ctx0, layer.wq_b, layer.wk_b, 0), layer.wv_b, 0);
            qkv = ggml_add(ctx0, qkv, qkv_b);
            cb(qkv, "wqkv_b", il);
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            qkv = ggml_clamp(ctx0, qkv, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(qkv, "wqkv_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_view_3d(ctx0, qkv, n_embd_head_q, n_head_q, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_q), qkv->nb[1], 0);
            Kcur = ggml_view_3d(ctx0, qkv, n_embd_head_k, n_head_k, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_k), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_3d(ctx0, qkv, n_embd_head_v, n_head_v, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_v), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        } else {
            Qcur = ggml_view_2d(ctx0, qkv, n_embd_q, n_tokens, qkv->nb[1], 0);
            Kcur = ggml_view_2d(ctx0, qkv, n_embd_k, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_2d(ctx0, qkv, n_embd_head_v * n_head_v, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        }
        if (!reshape) {
            Qcur = ggml_cont(ctx0, Qcur);
            Kcur = ggml_cont(ctx0, Kcur);
            Vcur = ggml_cont(ctx0, Vcur);
        }
    } else {
        // separate Q/K/V path
        Qcur = build_lora_mm(layer.wq, cur, layer.wq_s);
        if (reshape) {
            cb(Qcur, "Qcur", il);
        }
        if (layer.wq_b) {
            Qcur = ggml_add(ctx0, Qcur, layer.wq_b);
            if (reshape) {
                cb(Qcur, "Qcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Qcur = ggml_clamp(ctx0, Qcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Qcur, "Qcur_clamped", il);
        }
        Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
        if (reshape) {
            cb(Kcur, "Kcur", il);
        }
        if (layer.wk_b) {
            Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            if (reshape) {
                cb(Kcur, "Kcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Kcur = ggml_clamp(ctx0, Kcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Kcur, "Kcur_clamped", il);
        }
        Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
        if (reshape) {
            cb(Vcur, "Vcur", il);
        }
        if (layer.wv_b) {
            Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            if (reshape) {
                cb(Vcur, "Vcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Vcur = ggml_clamp(ctx0, Vcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Vcur, "Vcur_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_q, n_head_q, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, n_head_k, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head_v, n_head_v, n_tokens);
        }
    }

    if (reshape) {
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    }

    return { Qcur, Kcur, Vcur };
}


ggml_tensor * llm_graph_context::build_ffn(
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * up_s,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * gate_s,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * down_s,
         ggml_tensor * act_scales,
     llm_ffn_op_type   type_op,
   llm_ffn_gate_type   type_gate,
                 int   il) const {
    const llm_arch arch = model.arch;

    // NVFP4 support is currently restricted to
    // 1) LORA absence (*_s would be applied after LORA residual, which is incorrect)
    // 2) bias absense (*_s would be applied after bias addition, which is incorrect)
    // TODO: disambiguate LLM-architectural scales (which use *_s) from NVFP4 scale_2 (which also uses *_s currently)
    auto has_lora = [this](ggml_tensor * w) {
        if (!w) {
            return false;
        }
        for (const auto & lora : *loras) {
            if (lora.first->get_weight(w) != nullptr) {
                return true;
            }
        }
        return false;
    };

    auto is_scaled_low_precision = [](ggml_tensor * w) {
        return w && (w->type == GGML_TYPE_NVFP4 || w->type == GGML_TYPE_F8_E4M3);
    };

    GGML_ASSERT(!up_s   || !up_b   || !is_scaled_low_precision(up));
    GGML_ASSERT(!gate_s || !gate_b || !is_scaled_low_precision(gate));
    GGML_ASSERT(!down_s || !down_b || !is_scaled_low_precision(down));
    GGML_ASSERT(!up_s   || !is_scaled_low_precision(up)   || !has_lora(up));
    GGML_ASSERT(!gate_s || !is_scaled_low_precision(gate) || !has_lora(gate));
    GGML_ASSERT(!down_s || !is_scaled_low_precision(down) || !has_lora(down));

    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (up_s) {
        tmp = ggml_mul(ctx0, tmp, up_s);
        cb(tmp, "ffn_up_s", il);
    }

    if (gate) {
        switch (type_gate) {
            case LLM_FFN_SEQ:
                {
                    cur = build_lora_mm(gate, tmp);
                    cb(cur, "ffn_gate", il);
                } break;
            case LLM_FFN_PAR:
                {
                    cur = build_lora_mm(gate, cur);
                    cb(cur, "ffn_gate", il);
                } break;
        }

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

        if (gate_s) {
            cur = ggml_mul(ctx0, cur, gate_s);
            cb(cur, "ffn_gate_s", il);
        }

    } else {
        cur = tmp;
    }

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate && type_gate == LLM_FFN_PAR) {
                if (il >= 0) {
                    const float limit = hparams.swiglu_clamp_shexp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        if (arch == LLM_ARCH_GLM5NEXT) {
                            // The fork's glm5-next keeps the limit as the two clamps it is served with: the CUDA
                            // backend takes them into the mat-vec's epilogue (ggml_cuda_glu_limit), and that is the
                            // graph its kernels and tests were written and measured on. ggml_swiglu_clamp below is the
                            // same function in one node
                            tmp = ggml_clamp(ctx0, tmp, -limit, limit);
                            cb(tmp, "ffn_up_clamped", il);
                            cur = ggml_clamp(ctx0, cur, -INFINITY, limit);
                            cb(cur, "ffn_gate_clamped", il);
                            cur = ggml_swiglu_split(ctx0, cur, tmp);
                        } else if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0)) {
                            cur = ggml_swiglu_clamp(ctx0, cur, tmp, limit);
                        } else {
                            tmp = ggml_clamp(ctx0, tmp, -limit, limit);
                            cb(tmp, "ffn_up_clamped", il);
                            ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                            cb(gate_act, "ffn_silu", il);
                            gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                            cb(gate_act, "ffn_silu_clamped", il);
                            cur = ggml_mul(ctx0, gate_act, tmp);
                        }
                        cb(cur, "ffn_swiglu_limited", il);
                        type_gate = LLM_FFN_SEQ;
                        break;
                    }
                }

                cur = ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case LLM_FFN_GELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_GELU_ERF:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_erf_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_erf", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu_erf(ctx0, cur);
                cb(cur, "ffn_gelu_erf", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_RELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_reglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_reglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);

                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_sqr(relu)", il);
            } break;
        case LLM_FFN_SWIGLU:
            {
                cur = ggml_swiglu(ctx0, cur);
                cb(cur, "ffn_swiglu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            if (gate && type_gate == LLM_FFN_PAR) {
                // same alpha/limit constants as gpt-oss
                const float alpha = 1.702f;
                const float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, tmp, alpha, limit);
                cb(cur, "ffn_swiglu_oai", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                GGML_ABORT("LLM_FFN_SWIGLU_OAI_MOE requires a parallel gate");
            } break;
        case LLM_FFN_GEGLU:
            {
                cur = ggml_geglu(ctx0, cur);
                cb(cur, "ffn_geglu", il);
            } break;
        case LLM_FFN_GEGLU_ERF:
            {
                cur = ggml_geglu_erf(ctx0, cur);
                cb(cur, "ffn_geglu_erf", il);
            } break;
        case LLM_FFN_REGLU:
            {
                cur = ggml_reglu(ctx0, cur);
                cb(cur, "ffn_reglu", il);
            } break;
        case LLM_FFN_SITU:
            GGML_ABORT("not yet supported");
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx0, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }

    if (down) {
        cur = build_lora_mm(down, cur);
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE || arch == LLM_ARCH_JAIS2) {
            // GLM4, GLM4_MOE, and JAIS2 have numerical issues with F16 accumulators
            ggml_prec_set_acc(cur, GGML_PREC_BF16);
        }
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    if (down_s) {
        cur = ggml_mul(ctx0, cur, down_s);
        cb(cur, "ffn_down_s", il);
    }

    return cur;
}

// the rows (tokens of a ubatch) up to which Inkling 2's experts run gate and up as two products, so the CUDA backend fuses
// them with the SITU into one gated mat-vec; past them one product over the merged experts feeds the SITU op
static constexpr int64_t llama_inkling2_situ_max_rows = 16;

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
         llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * up_exps_s,
         ggml_tensor * gate_exps_s,
         ggml_tensor * down_exps_s,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
         ggml_tensor * gate_up_exps_cold,
         ggml_tensor * down_exps_cold) const {
    return build_moe_ffn(
        cur,
        gate_inp,  /* gate_inp_b  */ nullptr,
        up_exps,   /* up_exps_b   */ nullptr,
        gate_exps, /* gate_exps_b */ nullptr,
        down_exps, /* down_exps_b */ nullptr,
        exp_probs_b,
        n_expert,
        n_expert_used,
        type_op,
        norm_w,
        w_scale,
        gating_op,
        il,
        probs_in,
        gate_up_exps,
        /* gate_up_exps_b */ nullptr,
        up_exps_s,
        gate_exps_s,
        down_exps_s,
        selected_experts_in,
        post_exp_norm,
        post_exp_norm_eps,
        gate_up_exps_cold,
        down_exps_cold
    );
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,
         ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,
         ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,
         ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
        llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * gate_up_exps_b,
         ggml_tensor * up_exps_s,
         ggml_tensor * gate_exps_s,
         ggml_tensor * down_exps_s,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
         ggml_tensor * gate_up_exps_cold,
         ggml_tensor * down_exps_cold) const {
    const llm_arch arch = model.arch;
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    ggml_tensor * logits = nullptr;

    if (probs_in == nullptr) {
        logits = build_lora_mm(gate_inp, cur); // [n_expert, n_tokens]
        if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS || hparams.expert_router_f32) {
            // the reference computes the router in F32: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L565
            ggml_prec_set_acc(logits, GGML_PREC_F32);
        }
        cb(logits, "ffn_moe_logits", il);
    } else {
        logits = probs_in;
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx0, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
            {
                probs = ggml_soft_max(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:
            {
                probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
            {
                probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits)); // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // llama4 doesn't have exp_probs_b, and sigmoid is only used after top_k
    // see: https://github.com/meta-llama/llama-models/blob/699a02993512fb36936b1b0741e13c06790bcf98/models/llama4/moe.py#L183-L198
    if (arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    if (arch == LLM_ARCH_GROVEMOE) {
        selection_probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // select top n_group_used expert groups
    // https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py#L440-L457
    if (hparams.n_expert_groups > 1 && n_tokens > 0) {
        const int64_t n_exp_per_group = n_expert / hparams.n_expert_groups;

        // organize experts into n_expert_groups
        ggml_tensor * selection_groups = ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, hparams.n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

        ggml_tensor * group_scores = ggml_argsort_top_k(ctx0, selection_groups, 2); // [2, n_expert_groups, n_tokens]
        group_scores = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

        // get top n_group_used expert groups
        group_scores = ggml_sum_rows(ctx0, ggml_reshape_3d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
        group_scores = ggml_reshape_2d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx0, group_scores, hparams.n_group_used); // [n_group_used, n_tokens]
        cb(expert_groups, "ffn_moe_group_topk", il);

        // mask out the other groups
        selection_probs = ggml_get_rows(ctx0, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        selection_probs = ggml_set_rows(ctx0, ggml_fill(ctx0, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
        selection_probs = ggml_reshape_2d(ctx0, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    // select experts
    ggml_tensor * selected_experts = selected_experts_in;
    if (selected_experts == nullptr) {
        selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        cb(selected_experts->src[0], "ffn_moe_argsort", il);
    }
    cb(selected_experts, "ffn_moe_topk", il);

    if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
        // TODO: Use scalar div instead when/if implemented
        ggml_tensor * f_sel = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        selected_experts = ggml_cast(ctx0, ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts)), GGML_TYPE_I32);
        probs = ggml_reshape_3d(ctx0, probs, 1, hparams.n_expert, n_tokens);
    } else {
        probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    }

    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);


    if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max(ctx0, weights); // [n_expert_used, n_tokens]
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        if (arch == LLM_ARCH_DEEPSEEK41) {
            // model.py Gate.forward: weights / (sum + 1e-20); the sum can fall below the F16 clamp below
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, 1e-20f);
        } else if (hparams.expert_weights_norm_eps > 0.0f) {
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, hparams.expert_weights_norm_eps);
        } else {
            // Avoid division by zero, clamp to smallest number representable by F16
            weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        }
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);

    // benchmark only: the expert GEMMs use random ids, the router above is not changed
    if (cparams.moe_random_routing && n_expert == hparams.n_expert && n_expert_used <= hparams.n_expert_used_max() && n_tokens <= ubatch.n_tokens) {
        // fused top-k kernels write the router ids together with the weights, so keep the ids alive until here
        // the empty get_rows is skipped by the backends, it only adds this dependency
        ggml_build_forward_expand(gf, ggml_get_rows(ctx0, weights, ggml_view_2d(ctx0, selected_experts, 0, n_tokens, selected_experts->nb[1], 0)));

        selected_experts = build_inp_moe_ids(n_expert_used, n_tokens);

        // host experts: compute the ids on the device, as the router ids are, because the MoE cache and the expert copy read them there
        if (down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer)) {
            selected_experts = ggml_cont(ctx0, selected_experts);
        }
    }

    // compute the expert input before the slot lookup, so that the scheduler prefetches it for the CPU part (the router can read a different tensor)
    ggml_build_forward_expand(gf, cur);

    // the experts of host-resident layers may be read from the MoE cache (see llama_moe_cache::build_lookup)
    // a hot/cold two-bank layer is never cached: the cache spans the whole expert id space of one weight per role,
    // and the banks are per-bank tensors, so a slot lookup against them would read out of bounds
    const bool two_bank = gate_up_exps_cold != nullptr || down_exps_cold != nullptr;
    const llama_moe_cache_lookup cache = (moe_cache == nullptr || two_bank) ? llama_moe_cache_lookup{} :
        moe_cache->build_lookup(*this, { il, up_exps, gate_exps, down_exps, gate_up_exps, weight_before_ffn }, selected_experts);

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    if (weight_before_ffn) {
        // repeat cur to [n_embd, n_expert_used, n_tokens]
        ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);
        cur = ggml_mul(ctx0, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    const auto situ = [&](ggml_tensor * gate, ggml_tensor * up) {
        const float beta = hparams.situ_beta;
        const float lb = hparams.situ_linear_beta;
        ggml_tensor * out;
        if (cparams.fused_inkling2) {
            out = ggml_situ_split(ctx0, gate, up, beta, lb);
            res->add_fused_node({LLM_FUSED_OP_INKLING2_LAYER, out, il});
        } else {
            auto * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, gate, 1.0f/beta)), beta);
            act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, gate));
            if (lb > 0.0f) {
                up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f/lb)), lb);
            }
            out = ggml_mul(ctx0, act, up);
        }
        cb(out, "ffn_moe_situ", il);
        return out;
    };

    const auto sum_slots = [&](ggml_tensor * experts) {
        ggml_build_forward_expand(gf, experts);
        ggml_tensor * slots[LLAMA_MAX_EXPERTS] = {};
        const uint32_t n_slots = hparams.n_expert_used(il);
        GGML_ASSERT(n_slots > 0);
        for (uint32_t i = 0; i < n_slots; ++i) {
            slots[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);
            ggml_build_forward_expand(gf, slots[i]);
        }
        auto * sum = slots[0];
        for (uint32_t i = 1; i < n_slots; ++i) {
            sum = ggml_add(ctx0, sum, slots[i]);
            ggml_build_forward_expand(gf, sum);
        }
        return n_slots == 1 ? ggml_cont(ctx0, sum) : sum;
    };

    if (gate_up_exps && (gate_up_exps->flags & GGML_TENSOR_FLAG_META_EXPERT_BANKS) && !two_bank) {
        GGML_ASSERT(type_op == LLM_FFN_SITU && !weight_before_ffn && !gate_up_exps_b && !down_exps_b && !post_exp_norm);
        if (!loras->empty()) {
            throw std::runtime_error("rotated Inkling expert banks do not support LoRA");
        }
        if (!up_exps_s && !down_exps_s && n_tokens >= 1 && n_tokens <= 256) {
            auto * gu_base  = ggml_backend_meta_expert_bank(ctx0, gate_up_exps, false);
            auto * gu_bonus = ggml_backend_meta_expert_bank(ctx0, gate_up_exps, true);
            auto * dn_base  = ggml_backend_meta_expert_bank(ctx0, down_exps, false);
            auto * dn_bonus = ggml_backend_meta_expert_bank(ctx0, down_exps, true);
            auto * out = ggml_moe_expert_banks(ctx0, gu_base, gu_bonus, dn_base, dn_bonus,
                cur, selected_experts, weights, hparams.situ_beta, hparams.situ_linear_beta);
            cb(out, "ffn_moe_out", il);
            return out;
        }
        const auto bank = [&](bool bonus) {
            auto * gu = ggml_backend_meta_expert_bank(ctx0, gate_up_exps, bonus);
            auto * dn = ggml_backend_meta_expert_bank(ctx0, down_exps, bonus);
            auto * pair = build_lora_mm_id(gu, cur, selected_experts, up_exps_s, nullptr, false);
            const int64_t width = pair->ne[0]/2;
            auto * gate = ggml_view_3d(ctx0, pair, width, pair->ne[1], pair->ne[2], pair->nb[1], pair->nb[2], 0);
            auto * up = ggml_view_3d(ctx0, pair, width, pair->ne[1], pair->ne[2], pair->nb[1], pair->nb[2], width*pair->nb[0]);
            auto * projected = ggml_mul_mat_id(ctx0, dn, situ(gate, up), selected_experts);
            prec_policy.apply(projected);
            if (!bonus) {
                ggml_backend_meta_local_mat_id(projected);
            }
            ggml_tensor * out = projected;
            if (down_exps_s) {
                auto * scale = ggml_reshape_3d(ctx0, down_exps_s, 1, n_expert, 1);
                scale = ggml_repeat_4d(ctx0, scale, 1, n_expert, n_tokens, 1);
                out = ggml_mul(ctx0, out, ggml_get_rows(ctx0, scale, selected_experts));
            }
            return sum_slots(ggml_mul(ctx0, out, weights));
        };
        auto * base = bank(false);
        auto * bonus = bank(true);
        auto * out = ggml_add(ctx0, base, bonus);
        cb(out, "ffn_moe_out", il);
        return out;
    }

    // the hot/cold two-bank pack: hot experts [0, e_hot) live in gate_up_exps/down_exps, cold experts [e_hot, n_expert) in
    // gate_up_exps_cold/down_exps_cold. The router's ids stay global; each bank pins its mul_mat_id to its own range.
    // Under -sm tensor the per-device expert ranges come from the meta backend (hc-ggml-backend); on a single device the
    // ranges set here are what the kernels see. Either way the sum of the two banks is the full MoE output.
    if (two_bank) {
        GGML_ASSERT(gate_up_exps != nullptr && down_exps != nullptr);
        GGML_ASSERT(gate_up_exps_cold != nullptr && down_exps_cold != nullptr);
        const int64_t e_hot = gate_up_exps->ne[2];
        GGML_ASSERT(e_hot > 0 && gate_up_exps_cold->ne[2] > 0);
        GGML_ASSERT(e_hot + gate_up_exps_cold->ne[2] == n_expert);
        GGML_ASSERT(down_exps->ne[2] == e_hot && down_exps_cold->ne[2] == gate_up_exps_cold->ne[2]);
        GGML_ASSERT(type_op == LLM_FFN_SITU);
        GGML_ASSERT(!weight_before_ffn && !gate_up_exps_b && !down_exps_b && !post_exp_norm);
        // per-expert gate scales are meaningless for the merged (gate,up) bank; the up/down scales are applied below
        GGML_ASSERT(!gate_exps_s);
        if (!loras->empty()) {
            throw std::runtime_error("two-bank hot/cold Inkling expert packs do not support LoRA");
        }
#ifdef GGML_HAS_MOE_EXPERT_BANKS_RANGES
        const bool cold_fwht64 = hparams.moe_hot_cold_fwht64;
        if (cold_fwht64 && (up_exps_s || down_exps_s)) {
            throw std::runtime_error("inkling2: cold_fwht64 two-bank packs do not support per-expert scales");
        }
        // the fused op applies no per-expert scales; fall back to the general path when the pack carries them
        if (n_tokens >= 1 && (cold_fwht64 || n_tokens <= 256) && !up_exps_s && !down_exps_s) {
            auto * out = ggml_moe_expert_banks(ctx0, gate_up_exps, gate_up_exps_cold, down_exps, down_exps_cold,
                    cur, selected_experts, weights, hparams.situ_beta, hparams.situ_linear_beta);
            ggml_moe_expert_banks_set_ranges(out, 0, 1, (int32_t) e_hot, 1, (int32_t) n_expert);
            if (cold_fwht64) {
                ggml_moe_expert_banks_set_flags(out, GGML_MOE_EXPERT_BANKS_FLAG_BONUS_FWHT64);
            }
            cb(out, "ffn_moe_out", il);
            return out;
        }
#endif
        // general path: two banks, bank() reads only its own range of the global expert ids
        const auto apply_expert_scale = [&](ggml_tensor * t, ggml_tensor * s) {
            if (s == nullptr) {
                return t;
            }
            auto * sc = ggml_reshape_3d(ctx0, s, 1, n_expert, 1);
            sc = ggml_repeat_4d(ctx0, sc, 1, n_expert, n_tokens, 1);
            return ggml_mul(ctx0, t, ggml_get_rows(ctx0, sc, selected_experts));
        };
        const auto bank = [&](ggml_tensor * gu, ggml_tensor * dn, int64_t first) {
            auto * pair = build_lora_mm_id(gu, cur, selected_experts, nullptr, nullptr, false);
            GGML_ASSERT(pair->op == GGML_OP_MUL_MAT_ID);
            ggml_mul_mat_id_set_expert_range(pair, (int32_t) first, (int32_t) n_expert);
            pair = apply_expert_scale(pair, up_exps_s);
            const int64_t width = pair->ne[0]/2;
            auto * gate = ggml_view_3d(ctx0, pair, width, pair->ne[1], pair->ne[2], pair->nb[1], pair->nb[2], 0);
            auto * up   = ggml_view_3d(ctx0, pair, width, pair->ne[1], pair->ne[2], pair->nb[1], pair->nb[2], width*pair->nb[0]);
            cb(pair, first == 0 ? "ffn_moe_gate_up" : "ffn_moe_gate_up_cold", il);
            auto * act = situ(gate, up);
            auto * projected = ggml_mul_mat_id(ctx0, dn, act, selected_experts);
            ggml_mul_mat_id_set_expert_range(projected, (int32_t) first, (int32_t) n_expert);
            prec_policy.apply(projected);
            auto * down_scaled = apply_expert_scale(projected, down_exps_s);
            cb(down_scaled, first == 0 ? "ffn_moe_down" : "ffn_moe_down_cold", il);
            return sum_slots(ggml_mul(ctx0, down_scaled, weights));
        };
        auto * hot_out  = bank(gate_up_exps,      down_exps,      0);
        auto * cold_out = bank(gate_up_exps_cold, down_exps_cold, e_hot);
        auto * out = ggml_add(ctx0, hot_out, cold_out);
        cb(out, "ffn_moe_out", il);
        return out;
    }

    // the experts selected by mm_ids, up to the down projection, from the MoE cache if cached
    // ids are the selected experts, for the biases and scales
    auto build_experts = [&](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached) {
        ggml_tensor * up = nullptr;

        // Inkling 2's SITU at few rows: gate and up as two products over the halves of the merged experts, which the
        // CUDA backend runs as one gated mat-vec with the SITU in its epilogue (llama_inkling2_situ_max_rows).
        // cached is true on the no-cache route since the moe-cache move (951d465f5) made every caller pass it:
        // what keeps this path off the cache is that the ids are the router's own (mm_ids null), so run on it.
        static const bool merged_legacy = ggml_env_switch("LLAMA_INKLING2_MOE_MERGED_LEGACY");
        // Fall back to the merged projection when a LoRA targets gate_up_exps, since view names drop the adapter.
        const bool has_gate_up_lora = gate_up_exps && std::any_of(loras->begin(), loras->end(), [&](const auto & lora) {
            return lora.first->get_weight(gate_up_exps) != nullptr;
        });
        const bool split_gate_up = gate_up_exps && !has_gate_up_lora && type_op == LLM_FFN_SITU && cparams.fused_inkling2 && !merged_legacy &&
            mm_ids == nullptr && !up_exps_s && !gate_up_exps_b && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
            cur->ne[2] <= llama_inkling2_situ_max_rows;
        if (split_gate_up) {
            const int64_t n_ff = gate_up_exps->ne[1] / 2;
            ggml_tensor * gate_w = ggml_view_3d(ctx0, gate_up_exps, gate_up_exps->ne[0], n_ff, gate_up_exps->ne[2],
                    gate_up_exps->nb[1], gate_up_exps->nb[2], 0);
            ggml_tensor * up_w = ggml_view_3d(ctx0, gate_up_exps, gate_up_exps->ne[0], n_ff, gate_up_exps->ne[2],
                    gate_up_exps->nb[1], gate_up_exps->nb[2], n_ff*gate_up_exps->nb[1]);
            // the views are graph nodes: placed first, they leave the two products and the SITU next to each other
            ggml_build_forward_expand(gf, gate_w);
            ggml_build_forward_expand(gf, up_w);
            up = build_lora_mm_id(up_w, cur, ids, nullptr, nullptr, false); // [n_ff, n_expert_used, n_tokens]
            cb(up, "ffn_moe_up", il);
            cur = build_lora_mm_id(gate_w, cur, ids, nullptr, nullptr, false);
            cb(cur, "ffn_moe_gate", il);
        } else if (gate_up_exps) {
            // merged gate_up path: one mul_mat_id, then split into gate and up views
            ggml_tensor * gate_up = build_lora_mm_id(gate_up_exps, cur, ids, up_exps_s, mm_ids, cached); // [n_ff*2, n_expert_used, n_tokens]
            cb(gate_up, "ffn_moe_gate_up", il);

            if (up_exps_s) {
                cb(gate_up, "ffn_moe_gate_up_scaled", il);
            }

            if (gate_up_exps_b) {
                gate_up = ggml_add_id(ctx0, gate_up, gate_up_exps_b, ids);
                cb(gate_up, "ffn_moe_gate_up_biased", il);
            }

            const int64_t n_ff = gate_up->ne[0] / 2;
            cur = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
            cb(cur, "ffn_moe_gate", il);
            up  = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            cb(up, "ffn_moe_up", il);
        } else {
            // separate gate and up path
            up = build_lora_mm_id(up_exps, cur, ids, up_exps_s, mm_ids, cached); // [n_ff, n_expert_used, n_tokens]
            cb(up, "ffn_moe_up", il);

            if (up_exps_s) {
                cb(up, "ffn_moe_up_scaled", il);
            }

            if (up_exps_b) {
                up = ggml_add_id(ctx0, up, up_exps_b, ids);
                cb(up, "ffn_moe_up_biased", il);
            }

            if (gate_exps) {
                cur = build_lora_mm_id(gate_exps, cur, ids, gate_exps_s, mm_ids, cached); // [n_ff, n_expert_used, n_tokens]
                cb(cur, "ffn_moe_gate", il);
            } else {
                cur = up;
            }

            if (gate_exps_s) {
                cb(cur, "ffn_moe_gate_scaled", il);
            }

            if (gate_exps_b) {
                cur = ggml_add_id(ctx0, cur, gate_exps_b, ids);
                cb(cur, "ffn_moe_gate_biased", il);
            }
        }

        const bool has_gate = gate_exps || gate_up_exps;

        switch (type_op) {
            case LLM_FFN_SILU:
                if (gate_exps) {
                    if (il >= 0) {
                        const float limit = hparams.swiglu_clamp_exp[il];
                        constexpr float eps = 1e-6f;
                        if (limit > eps) {
                            if (arch == LLM_ARCH_GLM5NEXT) {
                                // the fork's glm5-next: the two clamps, as build_ffn above
                                up = ggml_clamp(ctx0, up, -limit, limit);
                                cb(up, "ffn_moe_up_clamped", il);
                                cur = ggml_clamp(ctx0, cur, -INFINITY, limit);
                                cb(cur, "ffn_moe_gate_clamped", il);
                                cur = ggml_swiglu_split(ctx0, cur, up);
                            } else if (arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0) || arch == LLM_ARCH_HY_V4) {
                                cur = ggml_swiglu_clamp(ctx0, cur, up, limit);
                            } else {
                                up = ggml_clamp(ctx0, up, -limit, limit);
                                cb(up, "ffn_moe_up_clamped", il);
                                ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                                cb(gate_act, "ffn_moe_silu", il);
                                gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                                cb(gate_act, "ffn_moe_silu_clamped", il);
                                cur = ggml_mul(ctx0, gate_act, up);
                            }
                            cb(cur, "ffn_moe_swiglu_limited", il);
                            break;
                        }
                    }
                }

                if (has_gate) {
                    cur = ggml_swiglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_swiglu", il);
                } else {
                    cur = ggml_silu(ctx0, cur);
                    cb(cur, "ffn_moe_silu", il);
                } break;
            case LLM_FFN_SITU:
                {
                    GGML_ASSERT(has_gate);
                    cur = situ(cur, up);
                } break;
            case LLM_FFN_GELU:
                if (has_gate) {
                    cur = ggml_geglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_geglu", il);
                } else {
                    cur = ggml_gelu(ctx0, cur);
                    cb(cur, "ffn_moe_gelu", il);
                } break;
            case LLM_FFN_SWIGLU_OAI_MOE:
                {
                    // TODO: move to hparams?
                    constexpr float alpha = 1.702f;
                    constexpr float limit = 7.0f;
                    cur = ggml_swiglu_oai(ctx0, cur, up, alpha, limit);
                    cb(cur, "ffn_moe_swiglu_oai", il);
                } break;
            case LLM_FFN_RELU:
                if (has_gate) {
                    cur = ggml_reglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_reglu", il);
                } else {
                    cur = ggml_relu(ctx0, cur);
                    cb(cur, "ffn_moe_relu", il);
                } break;
            case LLM_FFN_RELU_SQR:
                if (has_gate) {
                    // TODO: add support for gated squared relu
                    GGML_ABORT("fatal error: gated squared relu not implemented");
                } else {
                    cur = ggml_relu(ctx0, cur);
                    cur = ggml_sqr(ctx0, cur);
                    cb(cur, "ffn_moe_relu_sqr", il);
                } break;
            default:
                GGML_ABORT("fatal error");
        }

        // TODO: this graph-level rescaling should only be applied when the corresponding backend does not support
        //       ggml_prec_set_src(experts, GGML_PREC_BF16, 1);
        //       the amax op cannot be split across devices, so these architectures are denied -sm tensor [TAG_MOE_AMAX_SCALE]
        //       ref: https://github.com/ggml-org/llama.cpp/pull/30656#issuecomment-6269597922
        llm_graph_amax_src1 amax_src1 = { nullptr, nullptr };

        if (arch == LLM_ARCH_MISTRAL4 || arch == LLM_ARCH_MELLUM || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_LAGUNA) {
            amax_src1 = build_amax_src1_f16(cur);
            cur = amax_src1.res;
        }

        ggml_tensor * experts = build_lora_mm_id(down_exps, cur, ids, down_exps_s, mm_ids, cached); // [n_embd, n_expert_used, n_tokens]
        //ggml_prec_set_src(experts, GGML_PREC_BF16, 1); // (see TODO above)
        cb(experts, "ffn_moe_down", il);

        if (amax_src1.scale_s) {
            experts = ggml_mul(ctx0, experts, amax_src1.scale_s);
        }

        return experts;
    };

    ggml_tensor * experts = cache.slots == nullptr ?
        build_experts(cur, selected_experts, nullptr, true) :
        moe_cache->build_experts(*this, cache, cur, selected_experts,
                [](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data) {
                    return (*static_cast<decltype(build_experts) *>(user_data))(cur, ids, mm_ids, cached);
                }, &build_experts);

    if (down_exps_s) {
        cb(experts, "ffn_moe_down_scaled", il);
    }

    if (down_exps_b) {
        experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    // an expert output can be scaled by a norm weight, then normalized, before the router weights apply
    if (post_exp_norm) {
        experts = ggml_mul(ctx0, experts, post_exp_norm);
        experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
        cb(experts, "ffn_moe_post_exp_norm", il);
    }

    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
    }

    auto * moe_out = sum_slots(experts);
    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

void llm_graph_context::split_inp_rows(ggml_tensor * tensor, int axis, bool outputs_only) const {
    if (cparams.n_seq_devices > 1) {
        const auto counts = ubatch.device_rows(cparams.n_seq_devices, outputs_only);
        ggml_backend_meta_split_input(tensor, axis, counts.data(), counts.size());
    }
}

ggml_tensor * llm_graph_context::build_output_rows(ggml_tensor * tensor, ggml_tensor * ids) const {
    return cparams.n_seq_devices > 1 ? ggml_backend_meta_get_rows_local(ctx0, tensor, ids)
                                    : ggml_get_rows(ctx0, tensor, ids);
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd, float tok_scale) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    // mixed path (ubatch.is_mixed()): set_rows the token rows into a copy of the embd rows, with its own inputs as select branches must not share tensors
    // TODO: use inp->tokens and inp->embd once ggml_build_forward_select allows it
    const bool has_mixed = llm_arch_supports_mixed_batch(model.arch) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;

    const int64_t n_tok_rows = has_mixed ? llm_graph_n_tok_rows(ubatch) : 0;

    // we have 3 standard paths to produce the input embeddings for the first layer:
    // - embd0: extract from the token embeddings weight (`tok_embd`) using the input token ids
    // - embd1: pass raw embeddings, skipping the `tok_embd`
    // - embd2: mixed path of both tokens ids + raw embeddings (if supported)
    ggml_tensor * embd0 = nullptr;
    ggml_tensor * embd1 = nullptr;
    ggml_tensor * embd2 = nullptr;

    // construct the input tensors
    {
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
        split_inp_rows(inp->tokens, 0);
        cb(inp->tokens, "inp_tokens", -1);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        split_inp_rows(inp->embd, 1);
        cb(inp->embd, "inp_embd", -1);
        ggml_set_input(inp->embd);

        if (has_mixed) {
            inp->mixed_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tok_rows);
            cb(inp->mixed_tokens, "inp_mixed_tokens", -1);
            ggml_set_input(inp->mixed_tokens);
        }
    }

    // the embeddings placeholders for the 3 paths
    // we use ggml_build_forward_order to make the GET_ROWS ops stick at the beginning of the compute graph
    // this way the embeddings remain in the host buffer, and the GET_ROWS run before any other computations
    {
        embd0 = ggml_get_rows(ctx0, tok_embd, inp->tokens);
        ggml_build_forward_order(gf, embd0);

        embd1 = inp->embd;

        if (has_mixed) {
            embd2 = ggml_get_rows(ctx0, tok_embd, inp->mixed_tokens);
            ggml_build_forward_order(gf, embd2);
        }
    }

    // helper for extracting token embeddings with lora and padding
    // TODO: when lora is active, this is likely going to cause issues similar to https://github.com/ggml-org/llama.cpp/pull/30160
    //       need to add lora tests and refactor the logic to make the lora GET_ROWS go at the front of the graph
    auto build_tok = [&](ggml_tensor * cur, ggml_tensor * ids) {
        // a Hadamard-latent table stores rotated rows: restore the primal basis, h = s * (H z)
        if (hdmd) {
            if (const auto it = hdmd->inv.find(tok_embd); it != hdmd->inv.end()) {
                cur = llama_mul_mat_hadamard(ctx0, cur, it->second.rot);
                if (it->second.signs) {
                    cur = ggml_mul(ctx0, cur, it->second.signs);
                }
            }
        }

        // apply lora for embedding tokens if needed
        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(tok_embd);
            if (lw == nullptr) {
                continue;
            }

            const float adapter_scale = lora.second;
            const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

            ggml_tensor * inpL_delta = ggml_scale(ctx0, ggml_mul_mat(
                        ctx0, lw->b, // non-transposed lora_b
                        ggml_get_rows(ctx0, lw->a, ids)
                        ), scale);

            cur = ggml_add(ctx0, cur, inpL_delta);
        }

        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, hparams.n_embd_inp() - n_embd, 0, 0, 0);
        }

        return cur;
    };

    // select one of the 3 inputs, based on the batch contents
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    std::array<ggml_tensor *, 3> inps = {};

    // token embeddings path (ubatch.token != nullptr)
    inps[0] = build_tok(embd0, inp->tokens);

    // vector embeddings path (ubatch.embd != nullptr)
    inps[1] = embd1;

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    if (has_mixed) {
        inp->mixed_slots = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tok_rows);
        cb(inp->mixed_slots, "inp_mixed_slots", -1);
        ggml_set_input(inp->mixed_slots);

        inp->mixed_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->mixed_embd, "inp_mixed_embd", -1);
        ggml_set_input(inp->mixed_embd);

        // note: set_rows writes into its destination, so it gets a copy of the input
        ggml_tensor * embd_mixed = build_tok(embd2, inp->mixed_tokens);
        inps[2] = ggml_set_rows(ctx0, ggml_dup(ctx0, inp->mixed_embd), embd_mixed, inp->mixed_slots);

        assert(ggml_are_same_shape (inps[0], inps[2]));
        assert(ggml_are_same_stride(inps[0], inps[2]));
    }

    const int idx = ubatch.is_mixed() ? 2 : ubatch.token ? 0 : 1;

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), has_mixed ? 3 : 2, idx);

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    // NOTE: For deepstack models, only apply scale to token inputs (ie text-only input).
    //  Raw embeddings are assumed to be multimodal inputs that should not be scaled.
    const bool scale_tok_only = hparams.f_embedding_scale != 0.0f && hparams.n_deepstack_layers > 0;

    // For Granite architecture
    if (hparams.f_embedding_scale != 0.0f && !scale_tok_only) {
        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_scale(ctx0, cur, hparams.f_embedding_scale);
    }

    // scale the token rows only, applied after the select so that the graph is the same for any batch contents
    inp->scale_tok = tok_scale*(scale_tok_only ? hparams.f_embedding_scale : 1.0f);
    if (inp->scale_tok != 1.0f) {
        inp->scale_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, ubatch.n_tokens);
        cb(inp->scale_rows, "inp_scale_rows", -1);
        ggml_set_input(inp->scale_rows);

        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_mul(ctx0, cur, inp->scale_rows);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // make sure the produced embeddings are immediately materialized in the ggml graph
    // ref: https://github.com/ggml-org/llama.cpp/pull/18599
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_embd_state(llm_graph_input_embd_h * inp, int64_t n_embd_state) const {
    if (ubatch.data && !ubatch.data->embd_state_row.empty()) {
        GGML_ASSERT(h_nextn_src != nullptr && h_nextn_src->ne[0] == n_embd_state);

        inp->h_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->h_rows);
        ggml_set_name(inp->h_rows, "mtp_h_rows");

        return ggml_get_rows(ctx0, h_nextn_src, inp->h_rows);
    }

    ggml_tensor * h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_state, n_tokens);
    ggml_set_input(h);
    ggml_set_name(h, "mtp_h_input");

    return h;
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd(), hparams.rope_section_order);

    auto & cur = inp->pos;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    if (cparams.n_seq_devices > 1) {
        GGML_ASSERT(hparams.n_pos_per_embd() == 1);
        split_inp_rows(cur, 0);
    }
    ggml_set_input(cur);
    cb(cur, "inp_pos", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_attn_scale() const {
    auto inp = std::make_unique<llm_graph_input_attn_temp>(hparams.n_attn_temp_floor_scale, hparams.f_attn_temp_scale, hparams.f_attn_temp_offset, hparams.attn_temp_pow);

    auto & cur = inp->attn_scale;

    // this need to be 1x1xN for broadcasting
    cur = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(cur);
    cb(cur, "inp_attn_scale", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_out_ids() const {
    // note: when all tokens are output, we could skip this optimization to spare the ggml_get_rows() calls,
    //       but this would make the graph topology depend on the number of output tokens, which can interfere with
    //       features that require constant topology such as pipeline parallelism
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14275#issuecomment-2987424471
    //if (n_outputs < n_tokens) {
    //    return nullptr;
    //}

    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs);

    auto & cur = inp->out_ids;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    split_inp_rows(cur, 0, true);
    ggml_set_input(cur);
    ggml_set_name(cur, "out_ids");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_mean() const {
    auto inp = std::make_unique<llm_graph_input_mean>(cparams);

    auto & cur = inp->mean;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, ubatch.n_seqs_unq);
    ggml_set_input(cur);
    ggml_set_name(cur, "mean");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cls() const {
    auto inp = std::make_unique<llm_graph_input_cls>(cparams, model.arch);

    auto & cur = inp->cls;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_seqs_unq);
    ggml_set_input(cur);
    ggml_set_name(cur, "cls");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_moe_ids(int64_t n_used, int64_t n_rows) const {
    auto & ts = res->t_moe_ids;

    if (ts.empty()) {
        auto inp = std::make_unique<llm_graph_input_moe_ids>(hparams.n_expert);

        auto & cur = inp->ids;

        cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, hparams.n_expert_used_max(), n_tokens);
        ggml_set_input(cur);
        cb(cur, "inp_moe_ids", -1);

        ts.push_back(cur);

        res->add_input(std::move(inp));
    }

    // one tensor per shape: each distinct tensor is copied to the device on each ubatch
    for (auto * t : ts) {
        if (t->ne[0] == n_used && t->ne[1] == n_rows) {
            return t;
        }
    }

    ts.push_back(ggml_view_2d(ctx0, ts[0], n_used, n_rows, ts[0]->nb[1], 0));

    return ts.back();
}

ggml_tensor * llm_graph_context::build_inp_cross_embd() const {
    auto inp = std::make_unique<llm_graph_input_cross_embd>(cross);

    auto & cur = inp->cross_embd;

    // if we have the output embeddings from the encoder, use them directly
    // TODO: needs more work to be correct, for now just use the tensor shape
    //if (cross->t_embd) {
    //    cur = ggml_view_tensor(ctx0, cross->t_embd);

    //    return cur;
    //}

    const auto n_embd = !cross->v_embd.empty() ? cross->n_embd : hparams.n_embd_inp();
    const auto n_enc  = !cross->v_embd.empty() ? cross->n_enc  : hparams.n_ctx_train;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_enc);
    ggml_set_input(cur);
    ggml_set_name(cur, "cross_embd");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_enc() const {
    auto inp = std::make_unique<llm_graph_input_pos_bucket>(hparams);

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_enc");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_dec() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_pos_bucket_kv>(hparams, mctx_cur);

    const auto n_kv = mctx_cur->get_n_kv();

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_dec");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const {
    ggml_tensor * pos_bucket_1d = ggml_reshape_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1]);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);

    pos_bias = ggml_reshape_3d(ctx0, pos_bias, pos_bias->ne[0], pos_bucket->ne[0], pos_bucket->ne[1]);
    pos_bias = ggml_permute   (ctx0, pos_bias, 2, 0, 1, 3);
    pos_bias = ggml_cont      (ctx0, pos_bias);

    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_b,
         ggml_tensor * kq_mask,
         ggml_tensor * kv_rows,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
             int64_t   n_kv_max,
               float   kq_scale,
                 int   il,
                bool   mask_is_prefix,
         ggml_tensor * sparse_indices,
     const rel_pos   * rel) const {
    const bool v_trans = v->nb[1] > v->nb[2];

    // split the batch into streams if needed
    const auto n_stream = kv_rows ? kv_rows->ne[1] : k->ne[3];

    // the stream dim steps over one stream's worth of dim-2 (tokens): (ne[2]/n_stream) rows of stride nb[2].
    // q->nb[3]/n_stream only equals that for a contiguous q; nope-only MLA (glm5-next) passes a permuted
    // q_absorbed where nb[3] != ne[2]*nb[2], so using nb[3] read another head's queries for streams s >= 1.
    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[2]*(q->ne[2]/n_stream), 0);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    ggml_tensor * cur;

    const bool use_flash_attn = cparams.flash_attn && kq_b == nullptr && (!sinks || ggml_is_vector(sinks));
    GGML_ASSERT(!sparse_indices || use_flash_attn);
    GGML_ASSERT(use_flash_attn || kv_rows == nullptr);
    GGML_ASSERT(!rel || (use_flash_attn && !kv_rows && !sparse_indices));
    if (use_flash_attn) {
        GGML_ASSERT(kq_b == nullptr && "Flash attention does not support KQ bias yet");

        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        // this can happen when KV cache is not used (e.g. an embedding model with non-causal attn)
        if (k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }

        if (v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }

        GGML_ASSERT(!sparse_indices || kv_rows == nullptr);
        if (sparse_indices) {
            cur = ggml_flash_attn_ext_sparse(ctx0, q, k, v, sparse_indices, kq_scale);
        } else if (kv_rows) {
            cur = ggml_flash_attn_ext_rows(ctx0, q, k, v, kq_mask, kv_rows, kq_scale, hparams.f_max_alibi_bias,
                                           hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        } else {
            cur = ggml_flash_attn_ext(ctx0, q, k, v, rel && rel->swa_ring ? nullptr : kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                      hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        }
        res->add_fused_node({kv_rows ? LLM_FUSED_OP_FLASH_ATTN_KV_ROWS : rel ? LLM_FUSED_OP_FLASH_ATTN_REL_POS : LLM_FUSED_OP_FLASH_ATTN, cur, il});

        if (rel) {
            // the table and the query positions in the streams of q
            const int64_t n_tps = q->ne[1];
            if (rel->swa_ring) { cur->op_params[8] = 2; }
            ggml_flash_attn_ext_add_rel_pos(cur, ggml_reshape_4d(ctx0, rel->table, rel->table->ne[0], rel->table->ne[1], n_tps, n_stream),
                    ggml_reshape_2d(ctx0, rel->q_pos, n_tps, n_stream), rel->kv_pos);
            if (rel->sinks) {
                ggml_flash_attn_ext_add_rel_pos_sinks(cur, ggml_reshape_4d(ctx0, rel->sinks, q->ne[2], n_tps, 1, n_stream));
            }
            if (rel->weights) {
                ggml_flash_attn_ext_set_rel_pos_weights(cur, rel->weights);
            }
            ggml_flash_attn_ext_set_low_mean_mask(cur, rel->low_mean_mask);
            // a sequence's rows lie side by side in an equal split: a token and its drafts read the same cells
            ggml_flash_attn_ext_set_query_group(cur, cparams.rel_query_group && ubatch.equal_seqs() ? int(ubatch.n_seq_tokens) : 1);
            n_kv_max = rel->n_kv_max;
        }

        ggml_flash_attn_ext_add_sinks(cur, sinks);
        if (rel && rel->kv_runs) {
            ggml_flash_attn_ext_set_kv_runs(cur, rel->kv_runs);
            ggml_flash_attn_ext_set_swa_runs(cur, rel->swa_runs);
        }
        if (rel && rel->hot_kv && rel->hot_extent > 0) {
            ggml_tensor * hot_kv = ggml_permute(ctx0, rel->hot_kv, 0, 2, 1, 3);
            ggml_flash_attn_ext_set_hot_kv(cur, hot_kv, rel->hot_extent);
        }
        ggml_prec_set_acc(cur, GGML_PREC_F32);

        // one sequence, causal attention and no window: every row's mask is a prefix of the cells, unless the caller's
        // mask selects cells (sparse attention's top-k), whose live cells the kernel then finds by scanning the mask.
        // LLAMA_ATTN_SPARSE_MASK_PREFIX_LEGACY=1 tags the sparse masks too: the kernel then walks every cell
        static const bool sparse_prefix_legacy = ggml_env_switch("LLAMA_ATTN_SPARSE_MASK_PREFIX_LEGACY");
        ggml_flash_attn_ext_set_mask_prefix(cur, (mask_is_prefix || sparse_prefix_legacy) && cparams.n_seq_max == 1 &&
                                                 cparams.causal_attn && il >= 0 && !hparams.is_swa(il));

        // n_kv_max: a bound on each mask row's live cells, which a backend may then read alone (the sparse mode)
        GGML_ASSERT(n_kv_max >= 0 && n_kv_max <= INT32_MAX);
        ggml_flash_attn_ext_set_n_kv_max(cur, static_cast<int32_t>(n_kv_max));

        if (v_mla) {
#if 0
            // v_mla can be applied as a matrix-vector multiplication with broadcasting across dimension 3 == n_tokens.
            // However, the code is optimized for dimensions 0 and 1 being large, so this is inefficient.
            cur = ggml_reshape_4d(ctx0, cur, v_mla->ne[0], 1, n_head, n_tokens);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
#else
            // It's preferable to do the calculation as a matrix-matrix multiplication with n_tokens in dimension 1.
            // The permutations are noops and only change how the tensor data is interpreted.
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = build_cont(cur); // Needed because ggml_reshape_2d expects contiguous inputs.
#endif
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
    } else {
        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
        cb(kq, "kq", il);

        ggml_prec_set_acc(kq, GGML_PREC_BF16);

        if (model.arch == LLM_ARCH_GROK) {
            // need to do the following:
            // multiply by attn_output_multiplier
            // and then :
            // kq = 30 * tanh(kq / 30)
            // before the softmax below

            kq = ggml_tanh(ctx0, ggml_scale(ctx0, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping));
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled", il);
        }

        if (hparams.attn_soft_cap) {
            kq = ggml_scale(ctx0, kq, 1.0f / hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_1", il);
            kq = ggml_tanh (ctx0, kq);
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_2", il);
        }

        if (kq_b) {
            kq = ggml_add(ctx0, kq, kq_b);
            cb(kq, "kq_plus_kq_b", il);
        }

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
        ggml_soft_max_add_sinks(kq, sinks);
        cb(kq, "kq_soft_max", il);

        if (!v_trans) {
            // note: avoid this branch
            v = ggml_cont(ctx0, ggml_transpose(ctx0, v));
            cb(v, "v_cont", il);
        }

        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
        cb(kqv, "kqv", il);

        // for MLA with the absorption optimization, we need to "decompress" from MQA back to MHA
        if (v_mla) {
            kqv = ggml_mul_mat(ctx0, v_mla, kqv);
            cb(kqv, "kqv_mla", il);
        }

        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);

        // recombine streams
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

        if (!cparams.offload_kqv) {
            // all nodes between the KV store and the attention output are run on the CPU
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
    }

    ggml_build_forward_expand(gf, cur);

    return cur;
}

llm_graph_input_attn_no_cache * llm_graph_context::build_attn_inp_no_cache() const {
    auto inp = std::make_unique<llm_graph_input_attn_no_cache>(hparams, cparams);

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // note: there is no KV cache, so the KV values are the tokens of the batch, padded like the KV cache (see llama_kv_cache::get_n_kv)
    const int64_t n_kv = GGML_PAD(n_tokens, 256);

    inp->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
    ggml_set_input(inp->self_attn_mask.raw);
    cb(inp->self_attn_mask.raw, "self_kq_mask", -1);

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        inp->self_attn_mask_swa.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
        ggml_set_input(inp->self_attn_mask_swa.raw);
    } else {
        inp->self_attn_mask_swa.raw = nullptr;
    }

    return (llm_graph_input_attn_no_cache *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_no_cache * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    GGML_UNUSED(n_tokens);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    // [TAG_NO_CACHE_PAD]
    // TODO: if ubatch.equal_seqs() == true, we can split the three tensors below into ubatch.n_seqs_unq streams
    //       but it might not be worth it: https://github.com/ggml-org/llama.cpp/pull/15636
    //assert(!ubatch.equal_seqs() || (k_cur->ne[3] == 1 && k_cur->ne[3] == ubatch.n_seqs_unq));

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    // the KV values and the KQ bias are padded with zeros up to the KV dimension of the mask
    const int64_t n_kv_pad = kq_mask->ne[0] - k->ne[2];

    k = ggml_pad(ctx0, k, 0, 0, n_kv_pad, 0);
    v = ggml_pad(ctx0, v, 0, 0, n_kv_pad, 0);

    if (kq_b) {
        kq_b = ggml_pad(ctx0, kq_b, n_kv_pad, 0, 0, 0);
    }

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

// add back the per-(query-head, channel) V bias that cpy_v() subtracted from the cached V.
// v is a latent view of K for MLA-style paths (v_mla != nullptr), where V-centering is never
// loaded, so the guard is belt and braces. call before build_attn_scale_kv_output() and before
// any v_rot un-rotation: the bias lives in rotated, unscaled cache units, which is exactly the
// units attention output is in right out of build_attn_mha().
static ggml_tensor * apply_v_mean_center_addback(ggml_context * ctx, ggml_tensor * cur,
                                                 const llama_kv_cache_context * mctx, ggml_tensor * v_mla,
                                                 bool v_from_cache, int il) {
    // only when the V this attention read came from the (centered) cache; in training the
    // uncached v_cur goes straight into attention and must not get the add-back
    if (mctx == nullptr || v_mla != nullptr || !v_from_cache) {
        return cur;
    }
    const llama_kv_cache * kv = mctx->get_kv();
    if (kv == nullptr) {
        return cur;
    }
    ggml_tensor * b = kv->get_v_bias_addback(il);
    if (b == nullptr) {
        return cur;
    }
    if (b->type != cur->type) {
        b = ggml_cast(ctx, b, cur->type);
    }
    return ggml_add(ctx, cur, b);
}

static std::unique_ptr<llm_graph_input_attn_kv> build_attn_inp_kv_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_kv>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur, ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_k_rot();
    inp->self_v_rot = mctx_cur->get_v_rot();

    return inp;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur);
    inp->sched = sched;

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
}

static void build_attn_scale_kv_inputs(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        ggml_tensor * & q,
        ggml_tensor * & k,
        ggml_tensor * & v,
        int32_t il) {
    if (ggml_tensor * scale = mctx->get_k_scale(il)) {
        // Store K/s and move its dequant scale to Q: (Q*s) dot (K/s) = Q dot K.
        q = ggml_mul(ctx, q, scale);
        if (k) {
            k = ggml_div(ctx, k, scale);
        }
    }

    if (v) {
        // Store V/s here and restore its dequant scale after the weighted sum.
        ggml_tensor * scale = mctx->get_v_scale(il);
        if (scale) {
            v = ggml_div(ctx, v, scale);
        }
    }
}

static ggml_tensor * build_attn_scale_kv_output(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        ggml_tensor * cur,
        int32_t il) {
    if (ggml_tensor * scale = mctx->get_v_scale(il)) {
        // P*(V/s)*s = P*V.
        cur = ggml_mul(ctx, cur, scale);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla, // TODO: remove
            float     kq_scale,
            int       il) const {
    const llm_arch arch = model.arch;

    GGML_ASSERT(v_mla == nullptr);

    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    const auto * mctx_cur = inp->mctx;

    build_attn_scale_kv_inputs(ctx0, mctx_cur, q_cur, k_cur, v_cur, il);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    ggml_tensor * q = q_cur;
    ggml_tensor * k;
    ggml_tensor * v;

    if (cparams.training) {
        GGML_ASSERT(mctx_cur->get_n_kv() == n_tokens);

        k = k_cur;
        v = v_cur;
    } else {
        {
            const auto & k_idxs = inp->get_k_idxs();
            const auto & v_idxs = inp->get_v_idxs();

            // hook point for KV cache calibration tooling (e.g. tools/kv-mean-center): this is
            // exactly the K tensor that cpy_k() writes into the cache, after any RoPE/rotation
            // the architecture applies upstream
            cb(k_cur, "k_cache_in", il);
            cb(v_cur, "v_cache_in", il);

            ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
            ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
        }

        k = mctx_cur->get_k(ctx0, il);
        v = mctx_cur->get_v(ctx0, il);
    }

    const auto & kq_mask = inp->self_attn_mask.raw;
    const auto & kv_rows = inp->self_attn_mask.rows;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    cur = apply_v_mean_center_addback(ctx0, cur, mctx_cur, v_mla, !cparams.training, il);
    cur = build_attn_scale_kv_output(ctx0, mctx_cur, cur, il);
    cb(cur, "kqv_out", il);

    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    if (wo) {
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE || arch == LLM_ARCH_JAIS2) {
            // GLM4, GLM4_MOE, and JAIS2 have numerical issues with F16 accumulators
            cur = build_lora_mm(wo, cur);
            ggml_prec_set_acc(cur, GGML_PREC_BF16);
            if (wo_s) {
                cur = ggml_mul(ctx0, cur, wo_s);
            }
        } else {
            cur = build_lora_mm(wo, cur, wo_s);
        }
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k> build_attn_inp_k_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
    }

    return inp;
}

llm_graph_input_attn_k * llm_graph_context::build_attn_inp_k() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur);
    inp->sched = sched;

    return (llm_graph_input_attn_k *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const llm_arch arch = model.arch;

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = inp->self_attn_mask.raw;
    const auto & kv_rows = inp->self_attn_mask.rows;

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE) {
            // GLM4 and GLM4_MOE have numerical issues with F16 accumulators
            cur = build_lora_mm(wo, cur);
            ggml_prec_set_acc(cur, GGML_PREC_BF16);
            if (wo_s) {
                cur = ggml_mul(ctx0, cur, wo_s);
            }
        } else {
            cur = build_lora_mm(wo, cur, wo_s);
        }
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_fused_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    top_k = ggml_reshape_4d(ctx0, top_k, top_k->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);

    ggml_tensor * cur = ggml_top_k_mask(ctx0, kq_mask, top_k, nullptr, nullptr, nullptr);
    res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, cur, il});

    return cur;
}

ggml_tensor * llm_graph_context::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    if (cparams.fused_top_k_mask) {
        return build_fused_top_k_mask(kq_mask, top_k, il);
    }

    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

    // reshape KQ mask into tensor with rows of size 1:
    // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
    // this will be our source of zero values for unmasking top k mask elements
    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    // modify KQ mask by unmasking elements that are in top_k indices
    // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

    // reshape to restore the original shape of KQ mask:
    // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    // combine with the original kq mask
    return ggml_add(ctx0, kq_mask_top_k, kq_mask);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_dsa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
        ggml_tensor * top_k,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_cur = inp->mctx->get_mla();

    // store to KV cache
    // note: k_cur is null for layers that reuse the KV cache of another layer
    if (k_cur) {
        const auto & k_idxs = inp->get_k_idxs_mla();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    // top_k indexes the cells, and the indexer mask of the same type is built the same way
    // let's use it, so when no other layer reads the MLA mask is not allocated
    ggml_tensor * kq_mask = inp->self_attn_mask_mla.raw;
    if (inp->self_attn_mask_lid.raw->type == kq_mask->type) {
        kq_mask = inp->self_attn_mask_lid.raw;
    }

    ggml_tensor * kq_mask_top_k = build_top_k_mask(kq_mask, top_k, il);

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);

    // MLA: V is a view of the first n_embd_v elements of K
    const int64_t n_embd_v = v_cur ? v_cur->ne[0] : v_mla->ne[0];
    ggml_tensor * v = ggml_view_4d(ctx0, k, n_embd_v, k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    // a row's live cells are among its top_k: the kernel may read those alone
    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask_top_k, nullptr, sinks, v_mla, top_k->ne[0], kq_scale, il,
            /*mask_is_prefix =*/ false);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

// the iswa build_attn with the KQ mask and kv_rows given by the caller, which has to keep them in sync
static ggml_tensor * build_attn_iswa_impl(
        const llm_graph_context & gctx,
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * kq_mask,
        ggml_tensor * kv_rows,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il,
    const llm_graph_context::rel_pos * rel = nullptr) {
    ggml_context * ctx0 = gctx.ctx0;
    ggml_cgraph  * gf   = gctx.gf;

    const auto & hparams = gctx.hparams;
    const auto & cparams = gctx.cparams;

    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il];
    auto * v_rot = is_swa ? inp->self_v_rot_swa[il] : inp->self_v_rot[il];

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot) {
        if (v_cur) {
            v_cur = llama_mul_mat_hadamard(ctx0, v_cur, v_rot);
        }
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    build_attn_scale_kv_inputs(ctx0, mctx_cur, q_cur, k_cur, v_cur, il);

    // whole seq fits into batch in training mode
    const bool use_kv_cur = cparams.training && k_cur && v_cur;
    if (use_kv_cur) {
        GGML_ASSERT(mctx_cur->get_n_kv() == gctx.n_tokens);
    }

    const bool store_kv = !use_kv_cur || hparams.n_layer_kv_from_start >= 0;

    // expand each K/V stream immediately before its cache write when KV is on GPU so epilogue + SET_ROWS stay adjacent
    ggml_build_forward_expand(gf, q_cur);

    if (cparams.offload_kqv) {
        if (k_cur) {
            ggml_build_forward_expand(gf, k_cur);
            if (store_kv) {
                const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

                ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
                if (!is_swa && inp->self_hot_k_idxs && mctx_cur->has_kv_mixed()) {
                    ggml_build_forward_expand(gf, mctx_cur->cpy_k_hot(ctx0, k_cur, inp->self_hot_k_idxs, il));
                }
            }
        }

        if (v_cur) {
            ggml_build_forward_expand(gf, v_cur);
            if (store_kv) {
                const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();

                ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
                if (!is_swa && inp->self_hot_v_idxs && mctx_cur->has_kv_mixed()) {
                    ggml_build_forward_expand(gf, mctx_cur->cpy_v_hot(ctx0, v_cur, inp->self_hot_v_idxs, il));
                }
            }
        }
    } else {
        if (v_cur) {
            ggml_build_forward_expand(gf, v_cur);
        }
        if (k_cur) {
            ggml_build_forward_expand(gf, k_cur);
        }
        if (store_kv) {
            if (k_cur) {
                const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();
                ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
                if (!is_swa && inp->self_hot_k_idxs && mctx_cur->has_kv_mixed()) {
                    ggml_build_forward_expand(gf, mctx_cur->cpy_k_hot(ctx0, k_cur, inp->self_hot_k_idxs, il));
                }
            }
            if (v_cur) {
                const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();
                ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
                if (!is_swa && inp->self_hot_v_idxs && mctx_cur->has_kv_mixed()) {
                    ggml_build_forward_expand(gf, mctx_cur->cpy_v_hot(ctx0, v_cur, inp->self_hot_v_idxs, il));
                }
            }
        }
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = use_kv_cur ? k_cur : mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = use_kv_cur ? v_cur : mctx_cur->get_v(ctx0, il);

    llm_graph_context::rel_pos rel_local;
    const llm_graph_context::rel_pos * rel_use = rel;
    if (rel && !is_swa && !use_kv_cur && mctx_cur->has_kv_mixed() && rel->kv_pos && rel->kv_pos->ne[2] == 2) {
        rel_local = *rel;
        rel_local.hot_kv = mctx_cur->get_hot_kv(ctx0, il);
        rel_local.hot_extent = (int32_t) mctx_cur->get_hot_extent();
        rel_use = &rel_local;
    }

    ggml_tensor * cur = gctx.build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il, true, nullptr, rel_use);
    cur = apply_v_mean_center_addback(ctx0, cur, mctx_cur, v_mla, !use_kv_cur, il);
    cur = build_attn_scale_kv_output(ctx0, mctx_cur, cur, il);
    gctx.cb(cur, "kqv_out", il);

    if (v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
    }

    if (wo) {
        cur = gctx.build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il,
        ggml_tensor * kq_mask,
    const rel_pos   * rel) const {
    const bool is_swa = hparams.is_swa(il);

    if (!kq_mask) {
        kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
    }
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    return build_attn_iswa_impl(*this, inp, wo, wo_b, wo_s, q_cur, k_cur, v_cur, kq_b, kq_mask, kv_rows, sinks, v_mla, kq_scale, il, rel);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il];

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    // optionally store to KV cache
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    // MLA-style attention: the cached K is used as V
    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (k_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, k_rot);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

llm_graph_input_attn_cross * llm_graph_context::build_attn_inp_cross() const {
    auto inp = std::make_unique<llm_graph_input_attn_cross>(cross);

    const int32_t n_enc = !cross->v_embd.empty() ? cross->n_enc : hparams.n_ctx_train;

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    inp->cross_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_enc, n_tokens, 1, 1);
    ggml_set_input(inp->cross_attn_mask.raw);

    return (llm_graph_input_attn_cross *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_cross * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const auto & kq_mask = inp->cross_attn_mask.raw;
    const auto & kv_rows = inp->cross_attn_mask.rows;

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k_dsa> build_attn_inp_k_dsa_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_dsa_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs_mla = mctx_cur->get_mla()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_mla.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_mla(), ubatch, cparams);
    }

    {
        inp->self_k_idxs_lid = mctx_cur->get_lid()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_lid.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_lid(), ubatch, cparams, true);

        inp->self_k_rot_lid = mctx_cur->get_lid()->get_k_rot();
    }

    return inp;
}

llm_graph_input_attn_k_dsa * llm_graph_context::build_attn_inp_k_dsa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_context *>(mctx);

    auto inp = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur);
    inp->sched = sched;

    return (llm_graph_input_attn_k_dsa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_dsa_iswa * llm_graph_context::build_attn_inp_k_dsa_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_iswa_context *>(mctx);

    auto inp_dsa = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_dsa());
    inp_dsa->sched = sched;

    // build_attn_inp_k_impl rejects SWA caches, so construct the input directly
    auto inp_swa = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur->get_swa());
    inp_swa->sched = sched;

    inp_swa->self_k_idxs = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

    inp_swa->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa_iswa>(std::move(inp_dsa), std::move(inp_swa), mctx_cur);

    return (llm_graph_input_attn_k_dsa_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_kv_msa * llm_graph_context::build_attn_inp_kv_msa(bool msa_enabled) const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_msa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_msa>(hparams, cparams, mctx_cur);
    inp->sched = sched;

    const auto * mctx_base = mctx_cur->get_base();
    const auto * mctx_idx  = mctx_cur->get_idx();

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_base->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_base->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_base, ubatch, cparams);
    }

    inp->self_k_rot = mctx_base->get_k_rot();
    inp->self_v_rot = mctx_base->get_v_rot();

    if (msa_enabled) {
        inp->self_k_idxs_idx = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    }

    return (llm_graph_input_attn_kv_msa *) res->add_input(std::move(inp));
}

// TODO: maybe separate the inner implementation into a separate function
//       like with the non-sliding window equivalent
//       once sliding-window hybrid caches are a thing.
llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_cur);
    inp->sched = sched;

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->get_base()->build_input_v_idxs(ctx0, ubatch);
        if (mctx_cur->get_base()->has_kv_mixed()) {
            inp->self_hot_k_idxs = mctx_cur->get_base()->build_input_hot_idxs(ctx0, ubatch, "attn_inp_hot_k_idxs");
            inp->self_hot_v_idxs = mctx_cur->get_base()->build_input_hot_idxs(ctx0, ubatch, "attn_inp_hot_v_idxs");
        }

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs_swa = mctx_cur->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask_swa = build_attn_inp_attn_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_base()->get_k_rot();
    inp->self_v_rot = mctx_cur->get_base()->get_v_rot();

    inp->self_k_rot_swa = mctx_cur->get_swa()->get_k_rot();
    inp->self_v_rot_swa = mctx_cur->get_swa()->get_v_rot();

    return (llm_graph_input_attn_kv_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_iswa * llm_graph_context::build_attn_inp_k_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_k_iswa>(hparams, cparams, mctx_cur);
    inp->sched = sched;

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_swa.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_base()->get_k_rot();

    inp->self_k_rot_swa = mctx_cur->get_swa()->get_k_rot();

    return (llm_graph_input_attn_k_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_dsv4 * llm_graph_context::build_inp_dsv4() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);
    const auto * raw_ctx  = mctx_cur->get_raw();

    auto inp_raw = std::make_unique<llm_graph_input_dsv4_raw>(cparams, raw_ctx);

    const int64_t n_stream = mctx_cur->get_csa_plan(ubatch).n_stream;

    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "DSV4 expects SWA raw cache");

    inp_raw->self_k_idxs = raw_ctx->build_input_k_idxs(ctx0, ubatch);
    inp_raw->self_attn_mask.raw = dsv4_build_raw_kq_mask(ctx0, raw_ctx, ubatch, cparams, n_stream);

    inp_raw->self_k_rot = raw_ctx->get_k_rot();
    auto inp = std::make_unique<llm_graph_input_dsv4>(cparams, std::move(inp_raw), mctx_cur);

    dsv4_build_comp_inputs(ctx0, inp->inp_csa, mctx_cur->get_csa_plan(ubatch), "csa", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_hca, mctx_cur->get_hca_plan(ubatch), "hca", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_lid, mctx_cur->get_lid_plan(ubatch), "lid", cparams, n_stream);
    inp->inp_csa.k_rot = mctx_cur->get_csa()->get_k_rot();
    inp->inp_hca.k_rot = mctx_cur->get_hca()->get_k_rot();
    inp->inp_lid.k_rot = mctx_cur->get_lid()->get_k_rot();

    return (llm_graph_input_dsv4 *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy,
        ggml_tensor * state_copy_main,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows) const {

    GGML_UNUSED(rs_size);
    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    // Clear a single state which will then be copied to the other cleared states.
    // Note that this is a no-op when the view is zero-sized.
    // Only an f32 state is filled in the graph (a fill, not a scale by 0, so a NaN state clears too); the memory
    // context zeroes any other type's row on the host before the graph runs (llama_memory_recurrent::zero_rs_z).
    if (s->type == GGML_TYPE_F32) {
        ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
        ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0.0f));
    }

    // copy states
    // NOTE: assuming the copy destinations are ALL contained between rs_head and rs_head + n_rs
    // one gather of the states i0..n_rs (ubatch states then extra states), sized by n_rs so the reserve covers every split
    // {state_size, rs_size} -> {state_size, n_rs - i0}
    const int64_t i0 = n_rs - state_copy->ne[0];

    ggml_tensor * states_all = ggml_get_rows(ctx0, states, state_copy);

    ggml_tensor * output_states = get_state_rows ?
        get_state_rows(ctx0, states, state_copy_main) :
        ggml_view_2d(ctx0, states_all, state_size, n_seqs, states_all->nb[1], 0);
    ggml_build_forward_expand(gf, output_states);

    // copy extra states which won't be changed further (between n_seqs and n_rs)
    ggml_tensor * states_extra = ggml_view_2d(ctx0, states_all, state_size, n_rs - n_seqs, states_all->nb[1], (n_seqs - i0)*states_all->nb[1]);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_memory_recurrent_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_rs>(mctx_cur);

    // a row a sequence: the batch's rows and no others, since no other sequence's state is moved by the decode
    const int64_t n_rs   = rs_fixed_rows(mctx_cur) ? ubatch.n_seqs : mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;

    inp->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
    ggml_set_input(inp->s_copy);
    ggml_set_name(inp->s_copy, "rs_s_copy");

    inp->s_copy_main = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_tail = ggml_view_1d(ctx0, inp->s_copy, n_rs - 1, inp->s_copy->nb[0]);

    if (mctx_cur->n_devices() > 1) {
        const auto counts = ubatch.device_seqs(mctx_cur->n_devices());
        ggml_backend_meta_split_input(inp->s_copy, 0, counts.data(), counts.size());
        inp->s_copy_main = inp->s_copy;
    }

    inp->head = mctx_cur->get_head();
    inp->rs_z = mctx_cur->get_rs_z();

    return inp;
}

llm_graph_input_rs * llm_graph_context::build_rs_inp() const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    auto inp = build_rs_inp_impl(ctx0, ubatch, mctx_cur);

    return (llm_graph_input_rs *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows) const {
    const auto * kv_state = inp->mctx;

    if (cparams.n_seq_devices > 1) {
        GGML_ASSERT(state_size == s->ne[0] && n_seqs == inp->s_copy_main->ne[0]);
        return ggml_backend_meta_get_rows_local(ctx0, s, inp->s_copy_main);
    }

    if (inp->fixed_rows()) {
        // One device and a row a sequence: the batch's states are the rows s_copy names, read where they lie. The
        // decode moves no other row and clears none (the memory clears a new sequence's row before it), so the graph
        // holds neither the head nor rs_z, and is the same for any set of as many sequences
        GGML_ASSERT(state_size == s->ne[0] && n_seqs == inp->s_copy_main->ne[0]);
        ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);
        ggml_tensor * rows = get_state_rows ? get_state_rows(ctx0, states, inp->s_copy_main) : ggml_get_rows(ctx0, states, inp->s_copy_main);
        ggml_build_forward_expand(gf, rows);
        if (kv_state->rows_disjoint() && rows->op == GGML_OP_GET_ROWS) {
            rows->flags |= GGML_TENSOR_FLAG_ROWS_DISJOINT;
        }
        return rows;
    }

    inp->rs_z_baked |= s->type == GGML_TYPE_F32;

    // The batch's states are always read by their own get_rows (upstream v1.0.0's getter path), as this fork's graphs
    // read them before the merge: the CUDA backend folds that GET_ROWS into the recurrent kernel and into the conv
    // state's update (ggml_cuda_try_gdn_gather_skip, ggml_cuda_try_ssm_conv_state_update) for one sequence, or for
    // several under rows_disjoint. Upstream's one gather with views over it, which build_rs builds without a getter,
    // is a shape neither matches
    const llm_graph_get_rows_fn get_rows = get_state_rows ? get_state_rows : llm_graph_get_rows_fn(ggml_get_rows);

    // The states the decode leaves alone (the ids of rs_s_copy from its n_seqs'th on) are gathered by their own ids,
    // as before the merge. Upstream's tail (rs_s_copy from its second id) is that gather for one sequence only: for
    // several it also holds all of the batch's states but the first, read for nothing, and it is a gather of the
    // cache between the batch's GET_ROWS and the conv, where ggml_cuda_try_ssm_conv_state_update allows none. Every
    // recurrent layer of a step of several sequences then ran its conv-state chain unfused, seven launches for one
    // (1.3 ms of a 12-row decode of a qwen35 model on an RTX 5080)
    const int64_t n_extra    = inp->s_copy->ne[0] - n_seqs;
    ggml_tensor * state_copy = ggml_view_1d(ctx0, inp->s_copy, n_extra, n_seqs*inp->s_copy->nb[0]);

    ggml_tensor * rows = build_rs(s, state_copy, inp->s_copy_main, state_size, n_seqs,
                    kv_state->get_n_rs(), kv_state->get_head(), kv_state->get_size(), kv_state->get_rs_z(),
                    get_rows);
    // The memory keeps each sequence of the batch reading its state from the cell it is written to, or from one the
    // decode writes nothing to (llama_memory_recurrent::relocate_disjoint), whichever rows the ids name at a later
    // decode of this graph: the layer that writes the states may read them itself, a sequence at a time. The CUDA
    // backend then reads each row in the recurrent kernel and makes no copy of the batch's states (0.9 ms of a
    // 69-row target decode's 34 KDA layers on four RTX PRO 6000 S, Nov 11, 2026).
    if (kv_state->rows_disjoint() && rows->op == GGML_OP_GET_ROWS) {
        rows->flags |= GGML_TENSOR_FLAG_ROWS_DISJOINT;
    }
    return rows;
}

ggml_tensor * llm_graph_context::build_rs_cache_view(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs) const {
    const auto * kv_state = inp->mctx;

    const uint32_t n_rs     = kv_state->get_n_rs();
    const uint32_t rs_head  = kv_state->get_head();
    const  int32_t rs_zero  = kv_state->get_rs_z();

    inp->rs_z_baked |= s->type == GGML_TYPE_F32;

    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    // same cache hygiene as build_rs, minus the main gather (the consumer reads
    // per-seq rows via inp->s_copy_main directly, inside the GDN op).
    //
    // KNOWN LIMITATION (tracked follow-up): build_rs gathers the main rows
    // BEFORE this extra relocation, so an overlapping main row is read before
    // being overwritten. rows mode defers the main read into the consumer, and
    // s_copy() maps a main row to an arbitrary cache slot (idx*size + src0),
    // which can fall inside the extra destination [rs_head+n_seqs, rs_head+n_rs)
    // during a cache reorder -- so this relocation could clobber a main row the
    // consumer will later read. Not reachable on the current single-sequence
    // decode path, but it is a real multi-sequence hazard; the correct fix is
    // to order the relocation AFTER the GDN read (build_rs's read-before-write
    // ordering), which is a graph-dependency refactor left as follow-up.
    // Only an f32 state is filled in the graph (a fill, not a scale by 0, so a NaN state clears too); the memory
    // context zeroes any other type's row on the host before the graph runs (llama_memory_recurrent::zero_rs_z).
    if (s->type == GGML_TYPE_F32) {
        ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
        ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0.0f));
    }

    ggml_tensor * s_copy_extra = ggml_view_1d(ctx0, inp->s_copy, n_rs - n_seqs, n_seqs*inp->s_copy->nb[0]);
    ggml_tensor * states_extra = ggml_get_rows(ctx0, states, s_copy_extra);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return states;
}

ggml_tensor * llm_graph_context::build_rs_store_local(llm_graph_input_rs * inp, ggml_tensor * cache,
        ggml_tensor * states, uint32_t snapshot) const {
    GGML_ASSERT(inp->fixed_rows() && snapshot <= cparams.n_rs_seq);
    const bool local = cparams.n_seq_devices > 1;
    // a set of several sequences (a token they share) on one device: its state goes to the row of each of them
    const bool every_owner = !local && ubatch.n_seqs_unq > ubatch.n_seqs;
    if (inp->s_write_local.size() <= snapshot) { inp->s_write_local.resize(snapshot + 1, nullptr); }
    auto & rows = inp->s_write_local[snapshot];
    if (!rows) {
        rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, every_owner ? ubatch.n_seqs_unq : ubatch.n_seqs);
        if (local) {
            const auto counts = ubatch.device_seqs(cparams.n_seq_devices);
            ggml_backend_meta_split_input(rows, 0, counts.data(), counts.size());
        }
        ggml_set_input(rows);
    }
    states = ggml_cont_2d(ctx0, states, cache->ne[0], ubatch.n_seqs);
    if (local) {
        return ggml_backend_meta_set_rows_local(ctx0, cache, states, rows);
    }
    if (every_owner) {
        if (!inp->s_write_group) {
            inp->s_write_group = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_seqs_unq);
            ggml_set_input(inp->s_write_group);
        }
        states = ggml_get_rows(ctx0, states, inp->s_write_group);
    }
    // where every set is one sequence this is the form the several-device store has: a view of the slot, a cont of it
    // and a set_rows at each sequence's row, which the CUDA backend folds into the recurrent kernel
    return ggml_set_rows(ctx0, cache, states, rows);
}

ggml_tensor * llm_graph_context::build_rs_write_rows(
        llm_graph_input_rs * inp,
            int64_t   K,
            int64_t   n_seq_tokens,
            int64_t   n_seqs) const {
    const int64_t n_write = std::min(n_seq_tokens, K);

    if (inp->s_write_rows == nullptr) {
        inp->s_write_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_write * n_seqs);
        ggml_set_input(inp->s_write_rows);
        inp->s_write_K = K;
    }

    GGML_ASSERT(inp->s_write_K == K);
    GGML_ASSERT(inp->s_write_rows->ne[0] == n_write * n_seqs);

    return inp->s_write_rows;
}

void llm_graph_context::build_conv_state_store(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
        ggml_tensor * conv_x,
            int64_t   n_cols,
             size_t   offs) const {
    const auto * mctx_cur = inp->mctx;

    const int64_t n        = conv_x->ne[0] - n_cols; // n_seq_tokens
    const int64_t channels = conv_x->ne[1];
    const int64_t n_seqs   = conv_x->ne[2];

    if (inp->fixed_rows() && llm_arch_rs_by_row(model.arch)) {
        GGML_ASSERT(n_cols*channels == s->ne[0] && offs == 0);
        const int64_t count = std::min<int64_t>(n, 1 + cparams.n_rs_seq);
        for (int64_t snapshot = 0; snapshot < count; ++snapshot) {
            auto * window = ggml_view_3d(ctx0, conv_x, n_cols, channels, n_seqs,
                    conv_x->nb[1], conv_x->nb[2], ggml_row_size(conv_x->type, n - snapshot));
            ggml_build_forward_expand(gf, build_rs_store_local(inp, s, window, snapshot));
        }
        return;
    }

    const size_t row_size  = s->nb[1];
    const size_t cell_offs = mctx_cur->get_head()*row_size + offs;

    if (cparams.n_rs_seq == 0) {
        ggml_tensor * last = ggml_view_3d(ctx0, conv_x,
                n_cols, channels, n_seqs,
                conv_x->nb[1], conv_x->nb[2],
                ggml_row_size(conv_x->type, n));

        ggml_tensor * cell = ggml_view_2d(ctx0, s,
                n_cols*channels, n_seqs,
                row_size, cell_offs);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, cell));
        return;
    }

    // [TAG_RECURRENT_ROLLBACK_SPLITS]
    // this logic assumes that the last (n_rs_seq + 1) tokens of a sequence in a batch are inside
    //   the same ubatch, which `split_equal()` guarantees via its n_keep_tail argument
    // a rollback of k tokens reads slot k, and the memory allows k < n only (see rs_max), so slots from n on are left unwritten
    const int64_t K  = (int64_t) cparams.n_rs_seq + 1;
    const int64_t Kw = std::min(n, K);

    // each conv layer builds its own slot order {K-1, ..., 0}, on the device of the layer, and takes its tail
    // {Kw-1, ..., 0}; the size K never depends on the ubatch, so the reserved graph covers them all
    ggml_tensor * s_slot_rev = ggml_arange(ctx0, 0.0f, (float) K, 1.0f);
    s_slot_rev = ggml_scale_bias(ctx0, s_slot_rev, -1.0f, (float) (K - 1));
    s_slot_rev = ggml_cast(ctx0, s_slot_rev, GGML_TYPE_I32);
    cb(s_slot_rev, "s_slot_rev", -1);

    ggml_tensor * slot_order = ggml_view_1d(ctx0, s_slot_rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));

    // window w starts at column n - (Kw - 1) + w (ascending time) and is rollback slot Kw - 1 - w,
    // consecutive windows start one element apart, so they overlap
    ggml_tensor * windows = ggml_view_4d(ctx0, conv_x,
            n_cols, Kw, channels, n_seqs,
            ggml_element_size(conv_x), conv_x->nb[1], conv_x->nb[2],
            ggml_row_size(conv_x->type, n - (Kw - 1)));

    // [n_cols, slot, channel, seq] view of the cells of this ubatch
    ggml_tensor * slots = ggml_view_4d(ctx0, s,
            n_cols, K, channels, n_seqs,
            (size_t) mctx_cur->get_size()*row_size, ggml_row_size(s->type, n_cols), row_size,
            cell_offs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, slots, windows, slot_order));
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_load(
    llm_graph_input_rs * inp,
    const llama_ubatch & ubatch,
                   int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;

    const int64_t n_seqs  = ubatch.n_seqs;

    ggml_tensor * token_shift_all = mctx_cur->get_r_l(il);

    ggml_tensor * token_shift = build_rs(
            inp, token_shift_all,
            hparams.n_embd_r(), n_seqs);

    token_shift = ggml_reshape_3d(ctx0, token_shift, hparams.n_embd, token_shift_count, n_seqs);

    return token_shift;
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_store(
         ggml_tensor * token_shift,
  const llama_ubatch & ubatch,
                 int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;
    const auto n_embd = hparams.n_embd;

    const int64_t n_seqs = ubatch.n_seqs;

    const auto kv_head = mctx_cur->get_head();

    return ggml_cpy(
        ctx0,
        ggml_view_1d(ctx0, token_shift, n_embd * n_seqs * token_shift_count, 0),
        ggml_view_1d(ctx0, mctx_cur->get_r_l(il), hparams.n_embd_r()*n_seqs, hparams.n_embd_r()*kv_head*ggml_element_size(mctx_cur->get_r_l(il)))
    );
}

llm_graph_input_mem_hybrid * llm_graph_context::build_inp_mem_hybrid() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());
    inp_attn->sched = sched;

    auto inp = std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);
    inp->sched = sched;

    return (llm_graph_input_mem_hybrid *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_k * llm_graph_context::build_inp_mem_hybrid_k() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());
    inp_attn->sched = sched;

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_k>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);
    inp->sched = sched;

    return (llm_graph_input_mem_hybrid_k *) res->add_input(std::move(inp));
}

// The direct-index cutoff is max(4096, min(rows of a KV stream, this cap) * the cells a row reads through indices): a
// step whose cell view is narrower keeps the resident kernel, whose masks are rows x view. The cap is 2: with two rows
// or more the resident kernel is kept only for views under two rows' worth of cells, where it reads no slower than
// the indices do. LLAMA_KPOOL_DIRECT_ROW_CAP, read once a process, sets another; 8 is the rule as it was. The
// cell-capacity gate (llama_kv_cache::get_n_kv) keeps its own 8 whatever this is
static int64_t kpool_direct_row_cap() {
    static const int64_t cap = [] {
        const char * env = getenv("LLAMA_KPOOL_DIRECT_ROW_CAP");
        const int64_t value = env ? atoll(env) : 2;
        return value >= 1 ? value : 2;
    }();
    return cap;
}

// the buffer type the resident pool tables live in: the latent cache's, when every layer keeps it in one
static ggml_backend_buffer_type_t kpool_resident_buft(const llama_kv_cache * kv) {
    const auto layers = kv->get_layer_ids();
    ggml_backend_buffer_type_t buft = layers.empty() ? nullptr :
        ggml_backend_buffer_get_type(kv->get_k_storage(layers.front())->buffer);
    for (auto layer : layers) {
        if (ggml_backend_buffer_get_type(kv->get_k_storage(layer)->buffer) != buft) buft = nullptr;
    }
    if (buft && ggml_env_switch("LLAMA_KV_HOST")) {
        // Keep hot selection metadata on the owning GPU when latent history lives in RAM.
        buft = ggml_backend_dev_buffer_type(ggml_backend_buft_get_device(buft));
    }
    return buft;
}

llm_graph_input_kpool * llm_graph_context::build_inp_kpool(
        const llama_memory_hybrid_context * mctx_cur,
        ggml_tensor * kq_mask,
        bool scoring) const {
    const auto * mctx_attn = mctx_cur->get_attn();
    const auto * mctx_idx  = mctx_cur->get_idx();

    GGML_ASSERT(mctx_idx != nullptr && "a pooled indexer needs the indexer KV cache");

    const uint32_t kpool = hparams.indexer_kpool;
    GGML_ASSERT(kpool > 0);

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_attn, mctx_idx, kpool);
    inp->n_seq_devices = cparams.n_seq_devices;
    inp->sched = sched;
    inp->draft = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? mctx_cur->get_mtp_index() : nullptr;

    inp->k_idxs = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    ggml_set_input(inp->k_idxs);
    ggml_set_name(inp->k_idxs, "kpool_k_idxs");

    if (scoring) {
        const int64_t n_kv = mctx_attn->get_n_kv();

        // the cache's streams: must match build_attn_inp_kq_mask; get_n_stream() is the stream RANGE and is wrong
        const int64_t n_stream_kv = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;
        const int64_t n_tps_kv    = ubatch.n_tokens/n_stream_kv;

        // A unified pool's sequences take a stream each for the pool maps, out of the pool's bank, where the device makes
        // the maps from it: packed on one pool axis they were built from every cell for each sequence (0.85 ms a decode at
        // 8,192 cells and 6.38 ms at 131,072, 23 sequences on the Nov 9 fixture) and every row scored every sequence's pools
        std::vector<llama_seq_id> shared_seqs;
        bool shared = llm_graph_input_kpool::shared_streams(mctx_attn, ubatch, cparams, hparams, kpool, shared_seqs);
        if (shared) {
            const auto * kv   = mctx_attn->get_kv();
            auto       * buft = kpool_resident_buft(kv);
            bool supported = buft != nullptr;
            if (supported) {
                auto & views = kv->get_kpool_views();
                const auto * v = views.serve(kv->get_cells(shared_seqs[0]), shared_seqs[0], kpool, n_kv, llama_kpool_n_pools(n_kv, kpool));
                const auto bank = views.resident_bank(buft, v->resident_size(), cparams.n_seq_max, cparams.n_seq_devices);
                auto * probe = ggml_kpool_materialize(ctx0, bank->tensor, ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, 7, 1, 1),
                        kv->get_size(), kpool, n_kv, 1, 0, GGML_KPOOL_MATERIALIZE_FACTS);
                auto * device = ggml_backend_buft_get_device(buft);
                if (!device && ggml_backend_buft_is_host(buft)) device = ggml_backend_get_device(backend_cpu);
                supported = device && ggml_backend_dev_supports_op(device, probe);
            }
            if (!supported) {
                // said once: the cache keeps the packed maps from here on, built from every cell at each decode
                LLAMA_LOG_WARN("%s: the k-pool bank is not supported on this cache's device: a unified pool's sequences keep the packed pool maps\n", __func__);
                kv->get_kpool_views().bank_unsupported = true;
                shared = false;
            }
        }

        const int64_t n_stream = shared ? ubatch.n_seqs_unq : n_stream_kv;
        const int64_t n_tps    = ubatch.n_tokens/n_stream;

        // pool maps are per SEQUENCE; sized on the ubatch, not n_seq_max (256 in llama-embedding)
        const int64_t n_ps = (int64_t) ubatch.n_seqs_unq/n_stream;

        GGML_ASSERT(n_ps >= 1 && (int64_t) ubatch.n_seqs_unq == n_ps*n_stream);

        // sized on the ubatch's own sequences, not on n_kv: with --kv-unified the other conversations' cells would each add
        // a pool the indexer scores at -inf bias (a 16K prompt beside 100K cells of another took 869 ms of indexer, 73 ms
        // alone, on the Oct 29 lab box). The worst-case graph reserved at load is given no cells and takes the whole cache's
        // pools: its ubatch's sequences have no cells of their own, and sized on them it was outgrown by every ubatch of a long
        // read (a 45K first read reallocated the pinned buffer 44 times, 1.27 s, on the Oct 29 lab box, run 12)
        const llama_kpool_cells_fn cells_of = mctx_attn->is_full() ? llama_kpool_cells_fn() :
                llama_kpool_cells_fn([kv = mctx_attn->get_kv()](llama_seq_id s) -> const llama_kv_cells & {
            return kv->get_cells(s);
        });
        // With LLAMA_KV_SEQ_CELLS the reserved graph takes the pools sequences of that many positions give, each in a stream
        // of its own, not the cache's: its scores, their copy with the dump pools and the bias are pools x rows each. A step
        // outside that (llama_kpool_n_pools_reserve) still builds its own larger graph here
        const int64_t n_pools = mctx_attn->is_full() && cparams.n_seq_cells > 0 ?
                llama_kpool_n_pools_reserve(n_kv, kpool, n_ps, hparams.indexer_top_k,
                    llama_kpool_pool_pad(mctx_attn->get_kv()->get_n_pad_max(), kpool), cparams.n_seq_cells,
                    mctx_attn->get_kv()->get_pad_shared_wide()) :
                llama_kpool_n_pools_ubatch(cells_of, ubatch, mctx_attn->get_n_kv_pool(), kpool, n_stream, hparams.indexer_top_k,
                    llama_kpool_pool_pad(mctx_attn->get_n_pad(), kpool));
        const int64_t n_dump  = llama_kpool_select_k(n_pools, hparams.indexer_top_k, kpool);

        GGML_ASSERT(kq_mask->ne[0] == n_kv && kq_mask->ne[3] == n_stream_kv);

        GGML_ASSERT(kq_mask->ne[1] == n_tps_kv && "the pooled indexer needs an unpadded KQ mask");

        // Canonical tables live with the cache, shared by graph slots. DP stores each sequence's table on its owner, and a
        // unified pool of several sequences keeps them in one bank: its resident maps come from the bank or not at all
        const llama_kpool_views::view * resident_view = nullptr;
        ggml_tensor * resident_tensor = nullptr; // the view's table or the bank, after the decode's patches where it takes them
        // the graph reserved at load takes the resident path as a decode does, so its buffers are a decode's
        if ((!mctx_attn->is_full() || !ggml_env_switch("LLAMA_KV_HOST")) && n_ps == 1 && !kpool_resident_off() &&
                (shared || (!llm_graph_input_kpool::shared_pool(cparams, mctx_attn->get_kv()->get_kpool_views()) && (n_stream == 1 || cparams.n_seq_devices > 1)))) {
            const auto * kv = mctx_attn->get_kv();
            auto * buft = kpool_resident_buft(kv);
            if (buft) {
                auto & views = kv->get_kpool_views();
                if (cparams.n_seq_devices > 1) { views.reserve_views(cparams.n_seq_max); }
                views.begin();
                for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                    resident_view = views.serve(kv->get_cells(ubatch.seq_id_unq[s]), ubatch.seq_id_unq[s], kpool, n_kv, n_pools);
                    if (!resident_view) { break; }
                }
                GGML_ASSERT((resident_view || !shared) && "k-pool: a unified pool's streams need every sequence's view");
                if (resident_view) {
                    if (cparams.n_seq_devices > 1 || shared) {
                        inp->shared = shared;
                        if (shared) { inp->resident_seqs = shared_seqs; }
                        else { inp->resident_seqs.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq); }
                        inp->resident_table = views.resident_bank(buft, resident_view->resident_size(), cparams.n_seq_max, cparams.n_seq_devices);
                        inp->resident_rows = ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, 7, n_tps, n_stream);
                        const auto counts = ubatch.device_seqs(cparams.n_seq_devices);
                        if (cparams.n_seq_devices > 1) {
                            ggml_backend_meta_split_input(inp->resident_rows, 2, counts.data(), counts.size());
                        }
                    } else {
                        inp->resident_seq = ubatch.seq_id_unq[0];
                        inp->resident_table = resident_view->resident(buft);
                        inp->resident_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 6, n_tps);
                    }
                    auto * probe = ggml_kpool_materialize(ctx0, inp->resident_table->tensor, inp->resident_rows,
                            kv->get_size(), kpool, n_kv, n_pools, n_dump, GGML_KPOOL_MATERIALIZE_FACTS);
                    auto * device = ggml_backend_buft_get_device(buft);
                    if (!device && ggml_backend_buft_is_host(buft)) device = ggml_backend_get_device(backend_cpu);
                    if (!device || !ggml_backend_dev_supports_op(device, probe)) {
                        GGML_ASSERT(!shared && "k-pool: the bank was probed for a unified pool's streams");
                        inp->resident_table.reset();
                        inp->resident_seqs.clear();
                        inp->resident_rows = nullptr;
                        resident_view = nullptr;
                    } else {
                        ggml_set_input(inp->resident_rows);
                        ggml_set_name(inp->resident_rows, "kpool_resident_rows");
                        resident_tensor = inp->resident_table->tensor;
                        // A unified pool's bank takes a decode's changes as one input, written on the device before
                        // the maps are made (ggml_kpool_patch). As writes of their own they were 241 copies a decode to
                        // every device at 23 sequences, and all of set_inputs: 0.57 to 0.62 ms a decode, 0.009 to 0.015
                        // with the input, whatever the pool holds (fixture, two ranks, Nov 10, 2026). Room for a row put
                        // and a row taken a token: each changes its pool's cells' two facts and the pool's slots, fill
                        // and rep. What does not fit is still a write of its own, as a view's first upload is.
                        // LLAMA_KPOOL_PATCH_INPUT_LEGACY=1: every change a write
                        if (shared && !views.patch_writes_legacy) {
                            auto * patches = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 3, 2*ubatch.n_tokens*(3*kpool + 2));
                            auto * patched = ggml_kpool_patch(ctx0, resident_tensor, patches);
                            if (ggml_backend_dev_supports_op(device, patched)) {
                                ggml_set_input(patches);
                                ggml_set_name(patches, "kpool_resident_patches");
                                ggml_set_name(patched, "kpool_resident_patched");
                                inp->resident_patches = patches;
                                resident_tensor = patched;
                            }
                        }
                    }
                }
            }
        }
        auto materialize = [&](enum ggml_kpool_materialize_mode mode) {
            return ggml_kpool_materialize(ctx0, resident_tensor, inp->resident_rows,
                    mctx_attn->get_kv()->get_size(), kpool, n_kv, n_pools, n_dump, mode);
        };

        inp->pool_cells = resident_view ? materialize(GGML_KPOOL_MATERIALIZE_CELLS) :
                ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool*(n_pools + n_dump), n_stream);
        if (!resident_view) ggml_set_input(inp->pool_cells);
        ggml_set_name(inp->pool_cells, "kpool_pool_cells");

        inp->pool_cells_3d = ggml_reshape_3d(ctx0, inp->pool_cells, kpool, n_pools + n_dump, n_stream);

        inp->pool_bias = resident_view ? materialize(GGML_KPOOL_MATERIALIZE_BIAS) :
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_pools, n_tps, n_stream);
        if (!resident_view) ggml_set_input(inp->pool_bias);
        ggml_set_name(inp->pool_bias, "kpool_pool_bias");

        inp->pool_dump = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_dump, n_tps, n_stream);
        if (resident_view && cparams.n_seq_devices > 1) {
            const auto counts = ubatch.device_seqs(cparams.n_seq_devices);
            ggml_backend_meta_split_input(inp->pool_dump, 2, counts.data(), counts.size());
        }
        if (resident_view) inp->pool_dump = ggml_fill(ctx0, inp->pool_dump, -FLT_MAX);
        else ggml_set_input(inp->pool_dump);
        ggml_set_name(inp->pool_dump, "kpool_pool_dump");

        // the fused indexer wants f16; built once, shared by every indexer layer
        if (cparams.fused_lid) {
            inp->pool_bias_f16 = ggml_cast(ctx0,
                    ggml_reshape_4d(ctx0, inp->pool_bias, n_pools, n_tps, 1, n_stream),
                    GGML_TYPE_F16);
            ggml_set_name(inp->pool_bias_f16, "kpool_pool_bias_f16");
        }

        // the masks are n_kv wide a row: built on the device from O(n_kv + n_tps) facts, not written by the host and copied
        // to every card each ubatch. A 16K read beside 100K cells of another conversation spent 996 ms of host gaps and
        // 341 ms of host-to-device copies a card on them and the KQ mask (the Oct 29 lab box, run 11)
        static const bool mask_host = ggml_env_switch("LLAMA_KPOOL_MASK_HOST_LEGACY");

        if (mask_host) {
            // lossless in f16 (only 0.0f and -INFINITY), and f16 + f32 -> f16 adds the KQ mask uncast
            inp->sel_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, n_kv + kpool*n_dump, n_tps, 1, n_stream);
            ggml_set_input(inp->sel_mask);
            ggml_set_name(inp->sel_mask, "kpool_sel_mask");

            inp->cand_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, n_kv, n_tps, 1, n_stream);
            ggml_set_input(inp->cand_mask);
            ggml_set_name(inp->cand_mask, "kpool_cand_mask");
        } else {
            inp->mask_cells = resident_view ? materialize(GGML_KPOOL_MATERIALIZE_FACTS) :
                    ggml_new_tensor_4d(ctx0, GGML_TYPE_I32, n_kv, 2, n_ps, n_stream);
            if (!resident_view) ggml_set_input(inp->mask_cells);
            ggml_set_name(inp->mask_cells, "kpool_mask_cells");

            inp->mask_rows = ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, 4, n_tps, n_stream);
            ggml_set_input(inp->mask_rows);
            ggml_set_name(inp->mask_rows, "kpool_mask_rows");

            // sel_mask is the template a layer's own copy is made from (build_attn_sparse), and only cand_mask is shared
            inp->sel_mask = ggml_kpool_mask(ctx0, inp->mask_cells, inp->mask_rows, GGML_KPOOL_MASK_SEL, kpool*n_dump);
            ggml_set_name(inp->sel_mask, "kpool_sel_mask");

            inp->cand_mask = ggml_kpool_mask(ctx0, inp->mask_cells, inp->mask_rows, GGML_KPOOL_MASK_CAND, 0);
            ggml_set_name(inp->cand_mask, "kpool_cand_mask");
        }

        // n_new_max is an exact bound (a contiguous run of L tokens closes at most L/kpool + 1
        // pools), FIXED for the decode phase so the graph shape does not track pools-closed-this-
        // step; after a position mutation of a sequence of this ubatch every cached key of its sequences is stale, so it
        // must re-emit all of theirs
        const bool     rebuild   = mctx_attn->get_kv()->get_kpool_dirty(ubatch);
        const int64_t  n_new_max = rebuild ? n_pools : n_tps/kpool + n_ps;

        inp->n_new_max = (uint32_t) n_new_max;
        inp->rebuild   = rebuild;
        inp->n_tail    = llama_kpool_tail_max([kv = mctx_attn->get_kv()](llama_seq_id s) -> const llama_kv_cells & {
            return kv->get_cells(s);
        }, ubatch, kpool);
        static const bool direct_indices = !ggml_env_switch("LLAMA_KPOOL_DIRECT_INDICES_LEGACY");
        const int64_t tail_bound = std::max<int64_t>(1, inp->n_tail);
        const int64_t direct_bound = llama_kpool_n_kv_max((int64_t) kpool*n_dump, tail_bound);
        if (direct_indices && !ggml_env_switch("LLAMA_KPOOL_KQ_ADD_LEGACY") && inp->mask_cells && cparams.flash_attn && !hparams.use_alibi &&
                hparams.swa_type == LLAMA_SWA_TYPE_NONE && hparams.n_pos_per_embd() == 1 && !hparams.attn_soft_cap &&
                (int64_t) hparams.indexer_kpool*n_dump + tail_bound <= GGML_KPOOL_INDICES_MAX &&
                n_tps <= 65535 && n_stream <= 65535 &&
                n_kv >= std::max<int64_t>(4096, std::min<int64_t>(n_tps_kv, kpool_direct_row_cap())*direct_bound)) {
            auto * tail = ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, tail_bound, n_tps, n_stream);
            auto * selected = ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, kpool*n_dump, n_tps, n_stream);
            auto * probe = ggml_kpool_indices(ctx0, inp->mask_cells, inp->mask_rows, selected, tail,
                    kpool*n_dump, direct_bound);
            bool supported = true;
            for (auto layer : mctx_attn->get_kv()->get_layer_ids()) {
                const auto buft = ggml_backend_buffer_get_type(mctx_attn->get_kv()->get_k_storage(layer)->buffer);
                auto * device = ggml_backend_buft_get_device(buft);
                if (!device && ggml_backend_buft_is_host(buft)) device = ggml_backend_get_device(backend_cpu);
                supported &= device && (ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU ||
                    ggml_env_switch("LLAMA_KV_HOST")) && ggml_backend_dev_supports_op(device, probe);
            }
            if (supported) {
                inp->tail_cells = tail;
                ggml_set_input(inp->tail_cells);
            }
        }

        inp->pool_reps = resident_view ? materialize(GGML_KPOOL_MATERIALIZE_REPS) :
                ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_pools, n_stream);
        if (!resident_view) ggml_set_input(inp->pool_reps);
        ggml_set_name(inp->pool_reps, "kpool_pool_reps");

        inp->new_pool_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool*n_new_max, n_stream);
        ggml_set_input(inp->new_pool_cells);
        ggml_set_name(inp->new_pool_cells, "kpool_new_pool_cells");

        inp->new_pool_reps = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_new_max*n_stream);
        ggml_set_input(inp->new_pool_reps);
        ggml_set_name(inp->new_pool_reps, "kpool_new_pool_reps");

        if (!rebuild && inp->draft && inp->draft->can_reuse(ubatch, n_kv, kpool*n_dump, kpool)) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                auto row = inp->draft->backend_row(ubatch.seq_id[i][0]);
                if (!row) { inp->draft_rows.clear(); break; }
                inp->draft_rows.push_back(row);
                inp->draft_seqs.push_back(ubatch.seq_id[i][0]);
            }
            // a round's rows are in one bank or in a store each; rows of both kinds are read back through the host
            const bool banked = !inp->draft_rows.empty() && inp->draft_rows.front()->tensor->ne[1] > 1;
            for (const auto & row : inp->draft_rows) {
                if ((row->tensor->ne[1] > 1) != banked || (banked && row != inp->draft_rows.front())) {
                    inp->draft_rows.clear();
                    break;
                }
            }
            if (!inp->draft_rows.empty()) {
                ggml_tensor * joined = nullptr;
                if (cparams.n_seq_devices > 1) {
                    const auto & bank = inp->draft_rows.front();
                    for (const auto & row : inp->draft_rows) { GGML_ASSERT(row == bank); }
                    inp->draft_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
                    const auto counts = ubatch.device_rows(cparams.n_seq_devices);
                    ggml_backend_meta_split_input(inp->draft_ids, 0, counts.data(), counts.size());
                    ggml_set_input(inp->draft_ids);
                    joined = ggml_backend_meta_get_rows_local(ctx0, bank->tensor, inp->draft_ids);
                } else if (banked) {
                    // one bank of every slot's row (llama_kpool_draft::capture_backend_rows): the rows by their slots
                    const auto & bank = inp->draft_rows.front();
                    inp->draft_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
                    ggml_set_input(inp->draft_ids);
                    joined = ggml_get_rows(ctx0, bank->tensor, inp->draft_ids);
                } else {
                    for (const auto & row : inp->draft_rows) {
                        auto * t = ggml_reshape_2d(ctx0, row->tensor, kpool*n_dump, 1);
                        joined = joined ? ggml_concat(ctx0, joined, t, 1) : t;
                    }
                }
                inp->draft_top_k = ggml_reshape_3d(ctx0, joined, kpool*n_dump, n_tps, n_stream);
            } else {
                inp->draft_seqs.clear();
                inp->draft_top_k = ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, kpool*n_dump, n_tps, n_stream);
                ggml_set_input(inp->draft_top_k);
            }
            ggml_set_name(inp->draft_top_k, "kpool_mtp_top_k");
            inp->reuse_only = resident_view != nullptr;
            if (!inp->reuse_only) {
                // Unsupported membership layouts retain the full reference builder.
                for (auto * t : {inp->pool_cells, inp->pool_bias, inp->pool_dump, inp->pool_reps}) {
                    ggml_build_forward_expand(gf, t);
                }
            }
        }
    }

    if (cparams.n_seq_devices > 1 && scoring) {
        const auto counts = ubatch.device_seqs(cparams.n_seq_devices);
        for (const auto & item : std::initializer_list<std::pair<ggml_tensor *, int>>{
                {inp->pool_cells, 1}, {inp->pool_bias, 2}, {inp->pool_dump, 2}, {inp->pool_reps, 1},
                {inp->new_pool_cells, 1}, {inp->mask_cells, 3}, {inp->mask_rows, 2},
                {inp->tail_cells, 2}, {inp->draft_top_k, 2},
                {inp->mask_cells ? nullptr : inp->sel_mask, 3}, {inp->mask_cells ? nullptr : inp->cand_mask, 3}}) {
            if (item.first && item.first->op == GGML_OP_NONE) {
                ggml_backend_meta_split_input(item.first, item.second, counts.data(), counts.size());
            }
        }
        if (inp->draft_top_k && !inp->draft_ids && inp->draft_top_k->op != GGML_OP_NONE) {
            inp->draft_top_k = ggml_backend_meta_scatter(ctx0, inp->draft_top_k, 2, counts.data(), counts.size());
        }
        auto writes = counts;
        for (auto & count : writes) { count *= inp->n_new_max; }
        ggml_backend_meta_split_input(inp->new_pool_reps, 0, writes.data(), writes.size());
    }
    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn_sparse(
        llm_graph_input_attn_k * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
        ggml_tensor * top_k,
        ggml_tensor * sel_mask,
        ggml_tensor * cand_mask,
            int64_t   n_tail,
            float     kq_scale,
            int       il,
        ggml_tensor * tail_cells) const {
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    {
        const auto & k_idxs = inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = inp->self_attn_mask.raw;

    GGML_ASSERT(sel_mask->type == GGML_TYPE_F16 || sel_mask->type == GGML_TYPE_F32);
    GGML_ASSERT(sel_mask->type == cand_mask->type);
    // a unified pool's sequences have a stream each in the pool masks and one in the cache (llm_graph_input_kpool::shared):
    // the same rows in the same order
    const bool shared = cand_mask->ne[3] != kq_mask->ne[3];
    GGML_ASSERT(cand_mask->ne[0] == kq_mask->ne[0] && cand_mask->ne[1]*cand_mask->ne[3] == kq_mask->ne[1]*kq_mask->ne[3] &&
                (!shared || kq_mask->ne[3] == 1));
    GGML_ASSERT(sel_mask->ne[1] == cand_mask->ne[1] && sel_mask->ne[2] == cand_mask->ne[2] &&
                sel_mask->ne[3] == cand_mask->ne[3]);

    // sel_mask's columns past n_kv are the dump pools' (llm_graph_input_kpool::pool_dump): a row the top-k fills with
    // dump pools scatters into them, never twice into one cell, and they are dropped below
    const int64_t n_kv = cand_mask->ne[0];

    GGML_ASSERT(sel_mask->ne[0] >= n_kv);

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    static const bool kq_add = ggml_env_switch("LLAMA_KPOOL_KQ_ADD_LEGACY");
    bool direct = tail_cells && cparams.flash_attn && !kq_b && !kq_add && !hparams.use_alibi &&
        hparams.swa_type == LLAMA_SWA_TYPE_NONE && hparams.n_pos_per_embd() == 1 && !hparams.attn_soft_cap &&
        sel_mask->op == GGML_OP_KPOOL_MASK;
    // Keep the resident kernel for short contexts; full-row staging stays below the direct-index cutoff.
    const int64_t direct_bound = llama_kpool_n_kv_max(top_k->ne[0], std::max<int64_t>(1, n_tail));
    ggml_tensor * sparse_indices = nullptr;
    if (direct) {
        sparse_indices = ggml_kpool_indices(ctx0, sel_mask->src[0], sel_mask->src[1], top_k, tail_cells,
            sel_mask->ne[0] - n_kv, llama_kpool_n_kv_max(top_k->ne[0], tail_cells->ne[0]));
        if (shared) {
            sparse_indices = ggml_reshape_4d(ctx0, sparse_indices, sparse_indices->ne[0], kq_mask->ne[1], 1, 1);
        }
        // Index generation support does not imply support for the consuming attention kernel.
        auto * pq = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/k->ne[3], k->ne[3],
                q->nb[1], q->nb[2], q->nb[3]/k->ne[3], 0);
        pq = ggml_permute(ctx0, pq, 0, 2, 1, 3);
        auto * pk = ggml_permute(ctx0, k, 0, 2, 1, 3);
        auto * pv = ggml_permute(ctx0, v, 0, 2, 1, 3);
        if (v->nb[1] > v->nb[2]) { pv = ggml_transpose(ctx0, pv); }
        if (pk->type == GGML_TYPE_F32) { pk = ggml_cast(ctx0, pk, GGML_TYPE_F16); }
        if (pv->type == GGML_TYPE_F32) { pv = ggml_cast(ctx0, pv, GGML_TYPE_F16); }
        auto * probe = ggml_flash_attn_ext_sparse(ctx0, pq, pk, pv, sparse_indices, kq_scale);
        ggml_prec_set_acc(probe, GGML_PREC_F32);
        const auto buft = ggml_backend_buffer_get_type(mctx_cur->get_kv()->get_k_storage(il)->buffer);
        auto * device = ggml_backend_buft_get_device(buft);
        if (!device && ggml_backend_buft_is_host(buft)) { device = ggml_backend_get_device(backend_cpu); }
        direct = device && ggml_backend_dev_supports_op(device, probe);
        if (!direct) { sparse_indices = nullptr; }
    }
    if (ggml_env_switch("LLAMA_KV_HOST") && !direct &&
            (!cparams.flash_attn || kq_b ||
             n_kv >= std::max<int64_t>(4096, std::min<int64_t>(kq_mask->ne[1], kpool_direct_row_cap())*direct_bound))) {
        throw std::runtime_error("host KV requires flash attention and direct sparse indices above the staging cutoff");
    }
    ggml_tensor * mask_top_k = nullptr;
    if (direct) {
        cb(sparse_indices, "kpool_indices", il);
    } else {
        // ggml_set_rows writes THROUGH, and sel_mask is shared per ubatch: scatter into a copy. Built on the device, the copy
        // is the op made again, which writes the mask where the copy would read and write it
        ggml_tensor * mask_all = sel_mask->op == GGML_OP_KPOOL_MASK ?
            ggml_kpool_mask(ctx0, sel_mask->src[0], sel_mask->src[1], GGML_KPOOL_MASK_SEL, sel_mask->ne[0] - sel_mask->src[0]->ne[0]) :
            ggml_dup(ctx0, sel_mask);

        mask_all = ggml_view_4d(ctx0, mask_all, 1, mask_all->ne[0], mask_all->ne[1], mask_all->ne[3],
                mask_all->nb[0], mask_all->nb[1], mask_all->nb[2], 0);

        ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[2], 1,
                top_k->nb[1], top_k->nb[2], top_k->ne[2]*top_k->nb[2], 0);

        // a constant 0, never the cell's bias: scattering -inf would ERASE a zero granted to the
        // tail. f32 because CUDA only does SET_ROWS for f32
        ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
        if (cparams.n_seq_devices > 1) {
            const auto counts = ubatch.device_seqs(cparams.n_seq_devices);
            ggml_backend_meta_split_input(zeros, 3, counts.data(), counts.size());
        }
        zeros = ggml_fill(ctx0, zeros, 0.0f);

        mask_top_k = ggml_set_rows(ctx0, mask_all, zeros, top_k_3d);

        // the first n_kv columns are the mask; the dump columns are dropped here
        mask_top_k = ggml_view_4d(ctx0, mask_top_k, n_kv, mask_top_k->ne[2], 1, mask_top_k->ne[3],
                mask_top_k->nb[2], mask_top_k->nb[3], mask_top_k->nb[3], 0);

        mask_top_k = ggml_add(ctx0, mask_top_k, cand_mask);

        // ggml_flash_attn_ext asserts an f16 mask, and ggml_add would yield src0's f32
        if (mask_top_k->type == GGML_TYPE_F32 && kq_mask->type == GGML_TYPE_F16) {
            mask_top_k = ggml_cast(ctx0, mask_top_k, GGML_TYPE_F16);
        }

        // An empty, future or foreign-sequence cell stays masked whatever top-k said: cand_mask keeps only cells of the row's
        // sequence at or before its position (kpool_mask_row; test-kpool-input checks its zeros against the KQ mask's), so
        // adding the KQ mask changes nothing while that mask is 0 or -inf on those cells and -inf elsewhere. A window, ALiBi or
        // 2-D positions make it more than that, and it is added
        if (shared) {
            mask_top_k = ggml_reshape_4d(ctx0, mask_top_k, n_kv, kq_mask->ne[1], 1, 1);
        }
        if (kq_add || hparams.use_alibi || hparams.swa_type != LLAMA_SWA_TYPE_NONE || hparams.n_pos_per_embd() != 1) {
            mask_top_k = ggml_add(ctx0, mask_top_k, kq_mask);
        }
        cb(mask_top_k, "kpool_kq_mask", il);
    }

    // a row's live cells: its top_k pools' cells (top_k->ne[0] = r*select_k) and its tail, positions [(q + 1)/r*r, q]
    // (kpool_mask_row), at most r - 1 cells unless a sequence holds two cells at one position (an rm + add before the first
    // cell is gone), whose tail then has more. n_tail counts the longest tail of this ubatch in the cells, and set_input
    // asserts no row is granted more, so the bound holds every row's live cells; the compaction traps on one it does not
    GGML_ASSERT(n_tail >= (int64_t) hparams.indexer_kpool - 1);
    const int64_t n_kv_max = llama_kpool_n_kv_max(top_k->ne[0], direct ? tail_cells->ne[0] : n_tail);
    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, mask_top_k, nullptr, sinks, v_mla, n_kv_max, kq_scale, il,
            /*mask_is_prefix =*/ false, sparse_indices);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

llm_graph_input_mem_hybrid_iswa * llm_graph_context::build_inp_mem_hybrid_iswa(bool allow_packed_mask) const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, mctx_cur->get_recr());

    // build iswa attention input
    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        // Flash attention writes untransposed K and V at the same physical row.
        inp_attn->self_v_idxs = cparams.flash_attn ? inp_attn->self_k_idxs : attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);
        if (attn_ctx->get_base()->has_kv_mixed()) {
            inp_attn->self_hot_k_idxs = attn_ctx->get_base()->build_input_hot_idxs(ctx0, ubatch, "attn_inp_hot_k_idxs");
            inp_attn->self_hot_v_idxs = attn_ctx->get_base()->build_input_hot_idxs(ctx0, ubatch, "attn_inp_hot_v_idxs");
        }

        inp_attn->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams, false, allow_packed_mask);
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = cparams.flash_attn ? inp_attn->self_k_idxs_swa : attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask_swa.raw = build_attn_inp_kq_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams, false, allow_packed_mask);
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->get_k_rot();
    inp_attn->self_v_rot = attn_ctx->get_base()->get_v_rot();

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->get_k_rot();
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->get_v_rot();

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);
    inp->sched = sched;

    return (llm_graph_input_mem_hybrid_iswa *) res->add_input(std::move(inp));
}

void llm_graph_context::build_dense_out(
    ggml_tensor * dense_2,
    ggml_tensor * dense_2_b,
    ggml_tensor * dense_3) const {
    if (!cparams.embeddings || !(dense_2 || dense_2_b || dense_3)) {
        return;
    }
    ggml_tensor * cur = res->t_embd_pooled != nullptr ? res->t_embd_pooled : res->t_embd;
    GGML_ASSERT(cur != nullptr && "missing t_embd_pooled/t_embd");

    if (dense_2) {
        cur = ggml_mul_mat(ctx0, dense_2, cur);
    }
    if (dense_2_b) {
        cur = ggml_add(ctx0, cur, dense_2_b);
    }
    if (dense_3) {
        cur = ggml_mul_mat(ctx0, dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;
    ggml_build_forward_expand(gf, cur);
}


void llm_graph_context::build_pooling(
        ggml_tensor * cls,
        ggml_tensor * cls_b,
        ggml_tensor * cls_out,
        ggml_tensor * cls_out_b,
        ggml_tensor * cls_norm) const {
    const llm_arch arch = model.arch;

    if (!cparams.embeddings) {
        // a graph without logits still computes t_embd, so that it is never empty
        if (res->t_logits == nullptr && res->t_embd != nullptr) {
            ggml_build_forward_expand(gf, res->t_embd);
        }
        return;
    }

    ggml_tensor * inp = res->t_embd;

    //// find result_norm tensor for input
    //for (int i = ggml_graph_n_nodes(gf) - 1; i >= 0; --i) {
    //    inp = ggml_graph_node(gf, i);
    //    if (strcmp(inp->name, "result_norm") == 0 || strcmp(inp->name, "result_embd") == 0) {
    //        break;
    //    }

    //    inp = nullptr;
    //}

    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");

    ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            {
                cur = inp;
            } break;
        case LLAMA_POOLING_TYPE_MEAN:
            {
                ggml_tensor * inp_mean = build_inp_mean();
                cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
            } break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);
            } break;
        case LLAMA_POOLING_TYPE_RANK:
            {
                if (hparams.pooling_type_cls == LLAMA_POOLING_TYPE_MEAN) {
                    // modern bert with classifier_pooling = "mean" builds mean first then applies prediction head and classifier
                    // https://github.com/huggingface/transformers/blob/main/src/transformers/models/modernbert/modular_modernbert.py#L1404-1411
                    ggml_tensor * inp_mean = build_inp_mean();
                    cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
                } else {
                    ggml_tensor * inp_cls = build_inp_cls();
                    cur = ggml_get_rows(ctx0, inp, inp_cls);
                }

                // classification head
                // https://github.com/huggingface/transformers/blob/5af7d41e49bbfc8319f462eb45253dcb3863dfb7/src/transformers/models/roberta/modeling_roberta.py#L1566
                if (cls) {
                    cur = ggml_mul_mat(ctx0, cls, cur);
                    if (cls_b) {
                        cur = ggml_add(ctx0, cur, cls_b);
                    }
                    cur = ggml_unary(ctx0, cur, hparams.act_cls);
                    if (cls_norm) {
                        // head norm
                        cur = build_norm(cur, cls_norm, NULL, LLM_NORM, -1);
                    }
                }

                // some models don't have `cls_out`, for example: https://huggingface.co/jinaai/jina-reranker-v1-tiny-en
                // https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/blob/cb5347e43979c3084a890e3f99491952603ae1b7/modeling_bert.py#L884-L896
                // Single layer classification head (direct projection)
                // https://github.com/huggingface/transformers/blob/f4fc42216cd56ab6b68270bf80d811614d8d59e4/src/transformers/models/bert/modeling_bert.py#L1476
                if (cls_out) {
                    cur = ggml_mul_mat(ctx0, cls_out, cur);
                    if (cls_out_b) {
                        cur = ggml_add(ctx0, cur, cls_out_b);
                    }
                }

                // softmax for qwen3 reranker
                if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL) {
                    cur = ggml_soft_max(ctx0, cur);
                }
            } break;
        default:
            {
                GGML_ABORT("unknown pooling type");
            }
    }

    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;

    ggml_build_forward_expand(gf, cur);
}

void llm_graph_input_cand_draw::set_input(const llama_ubatch * ubatch) {
    if (!draw || !draw->buffer) {
        return;
    }
    const int64_t n_out = draw->ne[1];
    std::vector<int32_t> data(2 * (size_t) n_out, 0);
    std::vector<int32_t> proposals(reject ? ggml_nelements(reject) : 0, -1);
    std::map<llama_seq_id, uint32_t> seq_occ;
    int64_t row = 0;
    for (uint32_t i = 0; i < ubatch->n_tokens && row < n_out; ++i) {
        if (ubatch->output && !ubatch->output[i]) {
            continue;
        }
        if (cand_draw && ubatch->seq_id && ubatch->n_seq_id && ubatch->n_seq_id[i] == 1) {
            const llama_seq_id sid = ubatch->seq_id[i][0];
            const auto it = cand_draw->find(sid);
            if (it != cand_draw->end() && it->second.inv_temp > 0.0f) {
                int32_t inv_bits = 0;
                std::memcpy(&inv_bits, &it->second.inv_temp, sizeof(inv_bits));
                const uint32_t occ = it->second.row_off + seq_occ[sid]++;
                data[2*row + 0] = inv_bits;
                data[2*row + 1] = (int32_t) (it->second.seed + occ * 0x9e3779b9u);
                if (reject) {
                    if (const auto * desc = it->second.at(ubatch->pos[i])) {
                        std::copy(desc->begin(), desc->end(), proposals.begin() + row*reject->ne[0]);
                    }
                }
            }
        }
        ++row;
    }
    set_input_tensor(draw, data.data(), 0, data.size() * sizeof(int32_t));
    if (reject) {
        set_input_tensor(reject, proposals.data(), 0, ggml_nbytes(reject));
    }
}

bool llm_graph_input_cand_draw::can_reuse(const llm_graph_params & params) {
    cand_draw = params.cand_draw;
    return draw && draw->ne[1] == params.n_outputs;
}

llm_graph_input_cand_draw * llm_graph_context::build_inp_cand_draw() const {
    auto inp = std::make_unique<llm_graph_input_cand_draw>(cand_draw);
    inp->draw = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 2, n_outputs);
    ggml_set_input(inp->draw);
    ggml_set_name(inp->draw, "inp_cand_draw");
    if (reject_width) {
        inp->reject = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, reject_width, n_outputs);
        ggml_set_input(inp->reject);
        ggml_set_name(inp->reject, "inp_cand_reject");
    }
    return static_cast<llm_graph_input_cand_draw *>(res->add_input(std::move(inp)));
}

void llm_graph_input_cand_skip::set_input(const llama_ubatch * ubatch) {
    if (!ids || !ids->buffer) {
        return;
    }
    const int64_t width = ids->ne[0];
    const int64_t n_out = ids->ne[1];
    std::vector<int32_t> data((size_t) (width*n_out), -1);
    int64_t row = 0;
    for (uint32_t i = 0; i < ubatch->n_tokens && row < n_out; ++i) {
        if (ubatch->output && !ubatch->output[i]) {
            continue;
        }
        if (cand_skip && ubatch->seq_id && ubatch->n_seq_id && ubatch->n_seq_id[i] == 1) {
            const auto it = cand_skip->find(ubatch->seq_id[i][0]);
            if (it != cand_skip->end() && (int64_t) it->second.size() <= width) {
                std::copy(it->second.begin(), it->second.end(), data.begin() + row*width);
            }
        }
        ++row;
    }
    set_input_tensor(ids, data.data(), 0, data.size() * sizeof(int32_t));
}

bool llm_graph_input_cand_skip::can_reuse(const llm_graph_params & params) {
    cand_skip = params.cand_skip;
    return ids && ids->ne[0] == params.cparams.n_out_skip && ids->ne[1] == params.n_outputs;
}

ggml_tensor * llm_graph_context::build_inp_cand_skip() const {
    auto inp = std::make_unique<llm_graph_input_cand_skip>(cand_skip);
    inp->ids = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, cparams.n_out_skip, n_outputs);
    ggml_set_input(inp->ids);
    ggml_set_name(inp->ids, "inp_cand_skip");
    return static_cast<llm_graph_input_cand_skip *>(res->add_input(std::move(inp)))->ids;
}

ggml_tensor * llm_graph_context::build_cand_records(ggml_tensor * logits, int k, int n_vocab, bool first_nan) const {
    if (cand_skip && cparams.n_out_skip > 0) {
        return ggml_top_k_candidates_sample(ctx0, logits, nullptr, build_inp_cand_skip(), 1, cparams.n_logits_parts, n_vocab, true);
    }
    auto * inp = candidates_sample ? build_inp_cand_draw() : nullptr;
    if (inp && inp->reject) {
        return ggml_top_k_candidates_reject(ctx0, logits, inp->draw, inp->reject, k, cparams.n_logits_parts, n_vocab, first_nan);
    }
    return ggml_top_k_candidates_sample(ctx0, logits, inp ? inp->draw : nullptr, nullptr, k, cparams.n_logits_parts, n_vocab, first_nan);
}

// llama_set_output_candidates: one node takes the k largest logits of every output row, and the host reads those in place
// of the rows. -sm tensor: each device takes them from its share of the vocab, a part a device, so no row is gathered
void llm_graph_context::build_candidates() const {
    ggml_tensor * logits = res->t_logits_draft ? res->t_logits_draft : res->t_logits;
    if (cparams.n_out_candidates <= 0 || !samplers.empty() || !logits || n_outputs == 0) {
        return;
    }
    if (logits->type != GGML_TYPE_F32 || logits->ne[2] != 1 || logits->ne[3] != 1 || !ggml_is_contiguous(logits)) {
        return;
    }

    const int k = res->t_logits_draft ? cparams.n_out_candidates :
        (int) std::min<int64_t>(cparams.n_out_candidates, logits->ne[0]);

    res->t_cand = build_cand_records(logits, k, 0, candidates_first_nan);
    cb(res->t_cand, "result_candidates", -1);

    ggml_build_forward_expand(gf, res->t_cand);
}

void llm_graph_context::build_logits() const {
    // a pooled embeddings context outputs one vector per sequence, so its graph skips the LM head
    if (cparams.embeddings && pooling_type != LLAMA_POOLING_TYPE_NONE) {
        res->t_logits = nullptr;
    }

    // the models declare t_logits without expanding it, so the LM head is computed only when it is expanded here
    if (res->t_logits != nullptr) {
        ggml_build_forward_expand(gf, res->t_logits);
    }
}

void llm_graph_context::build_layer_inp_dev() const {
    if (!cparams.embeddings_layer_inp_dev || layer_inp_dev == nullptr) {
        return;
    }

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp->idxs);

    // row layout: [layer_0 | layer_1 | ...] in ascending layer id order
    int64_t col = 0;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }

        ggml_tensor * src = res->t_layer_inp[il];
        GGML_ASSERT(src != nullptr && "layer input tensor is null");
        GGML_ASSERT(src->ne[0] == n_embd);

        ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_embd, layer_inp_dev->ne[1], layer_inp_dev->nb[1], col*n_embd*ggml_element_size(layer_inp_dev));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, src, n_embd, n_tokens), inp->idxs));
        col++;
    }
    GGML_ASSERT(col*n_embd == layer_inp_dev->ne[0]);

    res->add_input(std::move(inp));
}

void llm_graph_context::build_h_nextn_dev() const {
    ggml_tensor * src = res->t_h_nextn;
    if (h_nextn_dev == nullptr || src == nullptr) {
        return;
    }

    // the device buffer is only enabled for the unmasked extraction, which has a row per batch token
    GGML_ASSERT(src->ne[0] == h_nextn_dev->ne[0] && ggml_nrows(src) == n_tokens);

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp->idxs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, h_nextn_dev, ggml_reshape_2d(ctx0, src, src->ne[0], n_tokens), inp->idxs));

    res->add_input(std::move(inp));
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits) {
        return;
    }

    std::array<ggml_tensor *, 2> outs;
    outs[0] = res->t_logits;

    auto inp_sampling = std::make_unique<llm_graph_input_sampling>(samplers);

    std::map<llama_seq_id, std::vector<uint32_t>> sampling_rows;
    uint32_t n_rows = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i]) {
            sampling_rows[ubatch.seq_id[i][0]].push_back(n_rows++);
        }
    }

    // A tensor/DP prompt ubatch with no output rows has nothing to sample or pad.
    const bool row_local = cparams.n_seq_devices > 1;
    if (n_rows == 0 && (cparams.logits_gather || row_local)) {
        return;
    }

    res->t_sampled.resize(n_rows, nullptr);
    res->t_sampled_probs.resize(n_rows, nullptr);
    res->t_sampled_logits.resize(n_rows, nullptr);
    res->t_candidates.resize(n_rows, nullptr);

    // res->t_logits will contain logits for all tokens that want the logits calculated (logits=1 or output=1)
    GGML_ASSERT(res->t_logits != nullptr && "missing t_logits tensor");

    // add a dummy row to keep the single-output graph static regardless of active samplers
    // multi-output graphs can still vary with the number of output rows
    // -sm tensor: each device holds its share of the vocab. A pad along the vocab gathers the rows on every device, bit
    // for bit (ggml-backend-meta.cpp, ggml_backend_meta_is_gather), and the samplers run on them as on one device; the
    // padding keeps each row 128-byte aligned
    const int64_t n_vocab = res->t_logits->ne[0];
    ggml_tensor * logits_t = res->t_logits;
    if (!row_local) {
        logits_t = cparams.logits_gather ?
            ggml_pad_ext(ctx0, logits_t, 0, (int) (32 - n_vocab % 32), 0, 1, 0, 0, 0, 0) :
            ggml_pad(ctx0, logits_t, 0, 1, 0, 0);
    }

    for (const auto & entry : samplers) {
        if (entry.second->iface->backend_reset) {
            entry.second->iface->backend_reset(entry.second);
        }
    }

    static const std::vector<uint32_t> no_rows;

    // every sampler builds n_outputs_max_per_seq chains, like the reserve, so the graph keeps its topology
    // whatever rows the ubatch outputs: a chain without a row works on the first row and is not selected
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        const auto & rows = it != sampling_rows.end() ? it->second : no_rows;

        for (uint32_t i = 0; i < cparams.n_outputs_max_per_seq; ++i) {
            const bool     active = i < rows.size();
            const uint32_t row    = active ? rows[i] : 0;
            const int      i_out  = active ? 1       : 0;

            ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, n_vocab, row * logits_t->nb[1]);
            // Copy each DP row on its owner: penalties can write it, and padding the split row axis would gather it.
            if (row_local) { logits_seq = ggml_cont(ctx0, logits_seq); }
            ggml_format_name(logits_seq, "logits_seq_%d_%u", seq_id, i);

            struct llama_sampler_data data = {
                /*.logits       =*/ logits_seq,
                /*.probs        =*/ nullptr,
                /*.sampled      =*/ nullptr,
                /*.candidates   =*/ nullptr,
            };

            assert(sampler->iface->backend_apply);
            sampler->iface->backend_apply(sampler, ctx0, gf, &data);

            if (data.sampled     != nullptr) { res->t_sampling_all.push_back(data.sampled);     }
            if (data.probs       != nullptr) { res->t_sampling_all.push_back(data.probs);       }
            if (data.logits      != nullptr) { res->t_sampling_all.push_back(data.logits);      }
            if (data.candidates  != nullptr) { res->t_sampling_all.push_back(data.candidates);  }

            if (data.sampled != nullptr) {
                if (active) {
                    res->t_sampled[row] = data.sampled;
                }
                outs[1] = data.sampled;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.probs != nullptr) {
                if (active) {
                    res->t_sampled_probs[row] = data.probs;
                }
                outs[1] = data.probs;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.logits != nullptr) {
                if (active) {
                    res->t_sampled_logits[row] = data.logits;
                }
                outs[1] = data.logits;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.candidates != nullptr) {
                if (active) {
                    res->t_candidates[row] = data.candidates;
                }
                outs[1] = data.candidates;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }
        }
    }

    for (const auto & [seq_id, sampler] : samplers) {
        inp_sampling->input_setters.emplace(seq_id, llama_sampler_backend_bind_inputs(sampler));
    }
    res->add_input(std::move(inp_sampling));

    // TODO: Call backend_accept after all samplers have been applied.
    /*
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        if (it == sampling_rows.end()) {
            continue;
        }

        for (uint32_t row : it->second) {
            ggml_tensor * selected_token = res->t_sampled[row];
            if (selected_token != nullptr && sampler->iface->backend_accept) {
                sampler->iface->backend_accept(sampler, ctx0, gf, selected_token);
            }
        }
    }
    */
}

int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    // TODO move to hparams if a T5 variant appears that uses a different value
    const int64_t max_distance = 128;

    if (bidirectional) {
        n_buckets >>= 1;
    }

    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;

    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = std::abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }

    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);
    relative_bucket += (relative_position < max_exact ? relative_position : relative_position_if_large);

    return relative_bucket;
}
