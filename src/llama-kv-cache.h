#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-kv-mixed.h"
#include "llama-memory.h"
#include "llama-resource-leases.h"

#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

class llama_kpool_views;
class llama_state_async;
class llama_kv_runs;
struct llama_kv_delta_state;

// GLM-5-Next pooled-key cache: the sequences whose cached pooled keys a position mutation left stale. Pools group cells by
// absolute position, so seq_add or seq_div regroups them while every cached key still looks complete. A ubatch holding a
// marked sequence re-emits every pool of its sequences and clears only their marks; a marked sequence the ubatch does not
// hold stays marked until a ubatch of its own (one flag for the cache, cleared by another sequence's ubatch, left it stale).
// Sticky by design: a mark that clears too early is silently wrong
struct llama_kpool_stale {
    // whether seq_add's shift of [p0, p1) by `shift` regroups pools of `kpool` cells: a cached key survives only if WHOLE pools
    // move, a shift by a multiple of kpool over a range that starts and ends on a pool boundary (p0 < 0: from the start,
    // p1 < 0: to the end, neither can be straddled)
    static bool shift_regroups(uint32_t kpool, llama_pos p0, llama_pos p1, llama_pos shift);

    void mark(llama_seq_id seq_id); // seq_id < 0: every sequence
    void inherit(llama_seq_id seq_id_src, llama_seq_id seq_id_dst);
    bool any  (const llama_ubatch & ubatch) const;
    void clear(const llama_ubatch & ubatch);

private:
    std::bitset<LLAMA_MAX_SEQ> seqs;
};

//
// llama_kv_cache
//

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        // lightning indexer keys are rotated with the indexer RoPE parameters
                       bool   is_indexer = false,
                         bool   host_mapped = false);

    ~llama_kv_cache() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    struct stage_plan {
        uint32_t strm = 0;
        uint32_t cell_count = 0;
        std::vector<std::pair<uint32_t, uint32_t>> ranges;
    };

    uint32_t get_n_stage() const { return n_stage; }
    bool stage_copy(llama_seq_id seq_id, uint32_t row, const std::function<ggml_backend_t(ggml_backend_dev_t)> & get_backend, stage_plan & plan) const;
    void state_write_staged(llama_io_write_i & io, llama_seq_id seq_id, uint32_t row, const stage_plan & plan) const;

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;
    uint32_t get_n_devices() const;
    llama_swa_type get_swa_type() const { return swa_type; }
    void set_state_transfers(llama_state_async * transfers) { state_transfers = transfers; }
    void add_state_seq_size(llama_state_seq_size & info) const;

    bool get_has_shift() const;

    // GLM-5-Next pooled-key cache, per sequence (llama_kpool_stale): seq_add/seq_div mark a sequence, a ubatch holding a
    // marked one rebuilds, and its set_input clears the ubatch's sequences
    void set_kpool_dirty(llama_seq_id seq_id) const;
    bool get_kpool_dirty(const llama_ubatch & ubatch) const;
    void clear_kpool_dirty(const llama_ubatch & ubatch) const;

    // the pooled-key input state kept from one ubatch to the next (llama-kv-cache-kpool.h); made at the first call
    llama_kpool_views & get_kpool_views() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph_build API
    //

    // the cells a graph attends: the cache's used cells padded to 256, or, for a step of at least 256 rows whose pooled
    // indexer scores, to n_pad_prefill (LLAMA_KV_PAD_PREFILL), so a prompt read in equal steps builds its graph once every
    // n_pad_prefill cells instead of every step; in a pool that sequences share, a scoring step of any length is padded
    // to at least n_pad_shared and a dense one to a power of two. Shared Inkling 2 and DSpark use wider buckets with hysteresis.
    // Shared scoring uses a separate cell capacity once the old span meets every row count's direct-index cutoff; ubatch supplies its tail bound.
    // Without it, keep the old span.
    // n_pad_used and n_kv_pool receive the original padding and span used to size the indexer's pools
    uint32_t get_n_kv(const slot_info & sinfo, const llama_ubatch * ubatch = nullptr, uint32_t * n_pad_used = nullptr,
            uint32_t * n_kv_pool = nullptr) const;

    void enable_swa_ring(uint32_t stride) { v_cells[0].enable_ring(stride); }
    void keep_inkling_span() { keep_span = true; }
    bool keeps_inkling_span() const { return pad_dense_inkling && keep_span; }

    // the widest padding used to size the indexer's pools
    uint32_t get_n_pad_max() const;

    // whether LLAMA_KV_PAD_SHARED widened the shared pad when the cache was made (pad_shared_wide)
    bool get_pad_shared_wide() const;

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    bool          has_kv_mixed() const { return kv_mixed_hot_rows > 0; }
    uint32_t      get_hot_extent() const { return kv_mixed_extent; }
    ggml_tensor * get_hot_kv(ggml_context * ctx, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_k_hot(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * hot_k_idxs, int32_t il) const;
    ggml_tensor * cpy_v_hot(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * hot_v_idxs, int32_t il) const;
    ggml_tensor * build_input_hot_idxs(ggml_context * ctx, const llama_ubatch & ubatch, const char * name) const;
    void          set_input_hot_idxs(ggml_tensor * k_dst, ggml_tensor * v_dst, const llama_ubatch * ubatch) const;
    void          kv_mixed_apply(const slot_info & sinfo, const llama_ubatch & ubatch);

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    // writes n_embd elements at element offset i_off, leaving the rest of the row untouched.
    // returns the ggml_set_rows result so a later gather chains off it as a real graph edge
    ggml_tensor * cpy_k_part(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il,
            int64_t n_embd, int64_t i_off) const;

    //
    // K-cache mean-centering (see docs/kv-mean-center.md)
    //

    // load a per-layer bias file (GGUF, tensors named "kv_bar.blk.<il>.k") and enable
    // mean-centering for every layer it covers: the bias is subtracted from the K vector
    // right before it is written into the cache in cpy_k().
    //
    // when require_q4_0 is true (the default, used by the --kv-mean-center CLI flag), loading
    // fails for any layer whose K cache type is not GGML_TYPE_Q4_0, since that is the only case
    // this feature is intended/validated for. require_q4_0 = false is used by tests to exercise
    // the exact same subtraction code path against an unquantized (e.g. F32) K cache, in order to
    // validate the softmax-invariance argument without confounding it with quantization error.
    //
    // returns false (and logs an error) on failure; the cache is left with centering disabled.
    bool load_kv_mean_center(const char * path, bool require_q4_0 = true);

    // add-back bias for the layer, or nullptr when V-centering was not loaded for it.
    // indexed by model layer id, for use from llama-graph.cpp. returns a 1-row tensor
    // suitable for ggml_add against the [n_embd, n_tokens] attention output.
    ggml_tensor * get_v_bias_addback(int32_t il) const;

    //
    // preparation API
    //

    struct capacity_probe_result {
        llama_resource_fit fit                    = llama_resource_fit::fits_hot;
        uint32_t           n_tokens_needed        = 0;
        uint32_t           n_cells_free           = 0;
        uint32_t           n_cells_pinned_blocked = 0;
        uint32_t           n_ubatches_checked     = 0;
    };

    // Read-only capacity probe over a planner-local overlay; never mutates live cells, heads or logs.
    capacity_probe_result probe_capacity(
            const std::vector<llama_ubatch> & ubatches,
            const llama_snapshot_pin_table  * pins = nullptr) const;

    bool can_fit(
            const std::vector<llama_ubatch> & ubatches,
            const llama_snapshot_pin_table  * pins = nullptr) const {
        return probe_capacity(ubatches, pins).fit == llama_resource_fit::fits_hot;
    }

    void set_snapshot_pin_table(llama_snapshot_pin_table * table) { snapshot_pins = table; }
    llama_snapshot_pin_table * get_snapshot_pin_table() const { return snapshot_pins; }

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);
    void ring_fork_copy(llama_context * lctx);
    bool has_pending_ring_fork() const { return !ring_fork.empty(); }

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    // purge: also remove the lower positions of a sequence that lost a cell to the slot, wherever their cells are
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch, bool purge = true);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    // the cache tensors and their buffers
    const llama_memory_bufs & get_bufs() const { return ctxs_bufs; }

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn, ggml_backend_sched_t sched = nullptr) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;
    // the position of each cell in the ubatch's streams, -1 for an empty cell: [n_kv, n_stream]
    void set_input_cell_pos(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // resident device-side inputs updated via pinned async delta uploads (single unified non-host stream)
    struct llama_kv_delta_stats {
        struct kind_t {
            uint64_t calls         = 0;
            uint64_t full_uploads  = 0;
            uint64_t delta_uploads = 0;
            uint64_t spans         = 0;
            uint64_t bytes         = 0;
        };

        kind_t cell_pos;
        kind_t kq_mask;
        kind_t kv_runs;
    };

    ggml_tensor * get_resident_cell_pos() const;
    void          sync_resident_cell_pos(ggml_tensor * dst, ggml_backend_sched_t sched, int64_t n_kv) const;
    ggml_tensor * get_resident_kq_mask(int64_t n_kv, int64_t n_tokens) const;
    bool          is_resident_kq_mask(const ggml_tensor * dst) const;
    ggml_tensor * get_resident_kv_runs(int64_t n_entries, int64_t n_rows_p1, int64_t cap_rows_p1 = 65) const;
    bool          is_resident_kv_runs(const ggml_tensor * dst) const;
    void          invalidate_delta_state() const;

    llama_kv_delta_stats get_delta_stats() const { return delta_stats; }
    void                 reset_delta_stats() const { delta_stats = {}; }

    // whether the runs of cells of each row's sequence (llama-kv-runs.h) fit n_max a row: a cache of one stream that owns
    // its cells, whose change log nothing else takes
    bool kv_runs_fit(const llama_ubatch & ubatch, uint32_t n_max) const;
    // the runs input of ggml_flash_attn_ext_set_kv_runs, after kv_runs_fit said yes to the ubatch
    void set_input_kv_runs(ggml_tensor * dst, const llama_ubatch * ubatch, ggml_backend_sched_t sched = nullptr) const;
    void write_kv_runs_host(const llama_ubatch & ubatch, int32_t * data, int64_t n_entries) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    const llama_model & model;
    const llama_hparams & hparams;

    // the context whose decodes use this cache (init_update): its streams can still read rows that state_clear zeroes
    llama_context * owner_context = nullptr;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;
        ggml_tensor * hot_kv = nullptr; // F16 [n_embd_k_gqa, 2*(hot_rows + 1), n_stream]
    };

    bool v_trans = true;  // the value tensor is transposed

    // see set_kpool_dirty. mutable: its only consumer runs from set_input, holding a const cache
    mutable llama_kpool_stale kpool_stale;

    mutable std::shared_ptr<llama_kpool_views> kpool_views;

    // the runs of cells a decode step reads (kv_runs_fit), made at the first call
    mutable std::shared_ptr<llama_kv_runs> kv_runs;

    // persistent device storage and pinned staging for cell_pos, packed kq_mask and kv_runs delta uploads
    mutable std::shared_ptr<llama_kv_delta_state> delta_state;
    mutable llama_kv_delta_stats delta_stats;
    const bool delta_inputs_legacy = false;
    const bool batch_delta_spans   = true;

    // optional snapshot source pin table protecting physical SWA rows from reuse during async D2H saves
    llama_snapshot_pin_table * snapshot_pins = nullptr;

    ggml_backend_buffer_type_t get_resident_buft() const;
    void sync_resident_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, bool block_uniform, ggml_backend_sched_t sched) const;
    void sync_resident_kv_runs(ggml_tensor * dst, const llama_ubatch * ubatch, ggml_backend_sched_t sched) const;

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // a scoring prompt step's padding (get_n_kv): LLAMA_KV_PAD_PREFILL, read when the cache is made, for a model with a
    // pooled indexer; 0 for any other model or when set to 0
    uint32_t n_pad_prefill = 0;

    // a scoring step's padding in a pool that sequences share (get_n_kv): 256 cells a sequence, for a model with a pooled
    // indexer; 0 for any other model, for a pool of one sequence, or with LLAMA_KV_PAD_SHARED_LEGACY=1 when the cache is
    // made
    uint32_t n_pad_shared = 0;

    // LLAMA_KV_PAD_SHARED=N made n_pad_shared wider than that when the cache was made: a session's graphs keep their
    // shape for N cells of its growth, and the graph reserved at load pads a session's runs where it added a padding
    bool pad_shared_wide = false;

    // Shared scoring cell capacity, independent of pool padding; LLAMA_KV_CELL_CAPACITY_LEGACY keeps the old span.
    uint32_t n_pad_cells = 0;

    // a pool that sequences share is padded to a power of two while it reads densely (get_n_kv); false for a pool of one
    // sequence or with LLAMA_KV_PAD_DENSE_LEGACY=1 when the cache is made
    bool pad_dense_shared  = false;
    bool pad_dense_inkling = false;
    bool keep_span = false;
    mutable uint32_t n_kv_bucket = 0; // last shared Inkling 2 or DSpark span

    // SWA
    const uint32_t n_swa = 0;
    uint32_t n_stage = 0;
    std::vector<std::vector<ggml_tensor *>> k_stage; // [row][ikv]
    std::vector<std::vector<ggml_tensor *>> v_stage; // [row][ikv]

    const bool is_indexer = false;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // Doc 18 section 3.5 (LLAMA_INKLING2_KV_MIXED): pre-store F16 hot ring per global layer.
    // Slot s holds K at row 2*s and V at row 2*s + 1; slot kv_mixed_hot_rows is an unread sink for cold-only tokens.
    uint32_t                           kv_mixed_extent   = 0;
    uint32_t                           kv_mixed_hot_rows = 0;
    std::vector<std::vector<uint32_t>> kv_mixed_slot_to_cell; // [stream][slot] -> cell or UINT32_MAX
    std::vector<std::vector<int32_t>>  kv_mixed_cell_to_slot; // [stream][cell] -> slot or -1
    struct hot_fifo {
        struct links {
            uint32_t bucket;
            uint32_t prev;
            uint32_t next;
        };
        uint32_t cursor = 0;
        std::vector<uint32_t> expiry;
        std::vector<links>    slots;
        std::vector<uint32_t> free;
    };
    std::vector<hot_fifo>              kv_mixed_fifo;        // [stream]
    std::vector<int64_t>               kv_mixed_hot_k_idxs;
    std::vector<int64_t>               kv_mixed_hot_v_idxs;
    mutable bool                       kv_mixed_dirty_all = true;
    mutable std::vector<uint32_t>      kv_mixed_dirty;

    bool kv_mixed_is_near(uint32_t strm, uint32_t cell) const;
    void kv_mixed_mark_dirty(uint32_t strm, uint32_t cell) const;
    void kv_mixed_unlink(uint32_t strm, const uint32_t * idxs, size_t n);
    void kv_mixed_make_room(uint32_t strm, size_t count);
    uint32_t kv_mixed_reserve(uint32_t strm, uint32_t cell);
    uint32_t kv_mixed_link(uint32_t strm, uint32_t cell, uint32_t bucket);
    void kv_mixed_reset_stream(uint32_t strm);
    void kv_mixed_reset();

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;
    llama_state_async * state_transfers = nullptr;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    // cells a forked ring sequence shares: a copy of the K/V rows is queued at seq_cp and drained during the next
    // update; the cells are re-checked then because either sequence may be removed before the update runs
    struct ring_fork_entry {
        uint32_t src, dst;
        llama_pos pos;
        llama_seq_id src_seq, dst_seq;
    };
    std::vector<ring_fork_entry> ring_fork;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    // K-cache mean-centering bias (see load_kv_mean_center()):
    //   k_bar[ikv] is indexed like `layers` and is nullptr for layers without a bias, or if
    //   centering was never enabled (k_bar.empty() in that case).
    //   each tensor is F32, shaped [n_embd_head_k(il), n_head_kv(il)] so it broadcasts against
    //   the [n_embd_head, n_head, n_tokens] k_cur tensor seen in cpy_k().
    std::vector<ggml_tensor *> k_bar;
    std::vector<ggml_context_ptr> k_bar_ctxs;
    std::vector<ggml_backend_buffer_ptr> k_bar_bufs;

    // V-cache mean-centering bias (same mechanism as K):
    //   v_bar[ikv]     per-(kv-head, channel) bias subtracted in cpy_v(), shaped
    //                  [n_embd_head_v(il), n_head_kv(il)] like k_bar
    //   v_bar_out[ikv] per-query-head bias for the add-back after attention, shaped
    //                  [n_embd_head_v(il) * n_head(il), 1] so it broadcasts over the
    //                  token dim of the [n_embd, n_tokens] attention output
    // subtraction at write + add-back at read is exact in exact arithmetic; only the
    // quantization error changes. empty when V-centering was never loaded.
    std::vector<ggml_tensor *> v_bar;
    std::vector<ggml_tensor *> v_bar_out;
    std::vector<ggml_context_ptr> v_bar_ctxs;
    std::vector<ggml_backend_buffer_ptr> v_bar_bufs;


    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const;
    void state_write_hot(llama_io_write_i & io, const cell_ranges_t & cr) const;
    void state_read_hot(llama_io_read_i & io, uint32_t strm, const slot_info & sinfo, bool has_expiry);

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo, llama_seq_id seq_id);

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

// llama_kv_cache::set_input_attn_mask on cells alone (dst in host memory): the mask of the ubatch's tokens over each stream's
// cells. scan_cells tests every cell of a row's first scan (LLAMA_KQ_MASK_SCAN_LEGACY=1); seq_bits takes a group of 64
// cells before the batch whole from the sequence's bits (off with LLAMA_KQ_MASK_SEQ_BITS_LEGACY=1); chunk_rows builds the
// rows of a prompt chunk from the sequences' bits, each row from the row before it, and returns whether it did (false:
// the scans built them)
// rows: the cell of each mask column per stream (llm_attn_mask::rows), nullptr if the columns are the cells
bool llama_kv_cache_set_input_kq_mask(
        ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, const llama_hparams & hparams,
        const std::vector<llama_kv_cells> & v_cells, const std::vector<uint32_t> & seq_to_stream,
        uint32_t n_swa, llama_swa_type swa_type, bool scan_cells, bool seq_bits,
        const int32_t * rows = nullptr, bool block_uniform = false, bool chunk_rows = true);

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_n_kv_rows() const;

    // The indexer's pool span before cell-capacity padding.
    uint32_t get_n_kv_pool() const;

    // The padding of the indexer's pool span for the current ubatch.
    uint32_t get_n_pad() const;

    // the stream RANGE s1 - s0 + 1 that get_k/get_v use as `ns`, not n_seqs_unq
    uint32_t get_n_stream() const;

    // physical stream behind view s; a global row for cell j is get_strm(s)*get_size() + j,
    // the convention set_input_k_idxs uses. needed by k-pool, which writes non-ubatch cells
    uint32_t get_strm(uint32_t s) const;

    const llama_kv_cache * get_kv() const;

    // the full-cache context the worst-case graph is reserved on (init_full). It is never applied, so a graph input sized on
    // the cells of its ubatch's sequences takes the whole cache instead
    bool is_full() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    bool          has_kv_mixed() const;
    uint32_t      get_hot_extent() const;
    ggml_tensor * get_hot_kv(ggml_context * ctx, int32_t il) const;
    ggml_tensor * cpy_k_hot(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * hot_k_idxs, int32_t il) const;
    ggml_tensor * cpy_v_hot(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * hot_v_idxs, int32_t il) const;
    ggml_tensor * build_input_hot_idxs(ggml_context * ctx, const llama_ubatch & ubatch, const char * name) const;
    void          set_input_hot_idxs(ggml_tensor * k_dst, ggml_tensor * v_dst, const llama_ubatch * ubatch) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_k_part(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il,
            int64_t n_embd, int64_t i_off) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn, ggml_backend_sched_t sched = nullptr) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;
    // the position of each cell in the ubatch's streams, -1 for an empty cell: [n_kv, n_stream]
    void set_input_cell_pos(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    bool full = false;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

    uint32_t n_kv_pool = 0;

    // The padding of n_kv_pool (llama_kv_cache::get_n_kv).
    uint32_t n_pad_kv = 256;

    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;
};
