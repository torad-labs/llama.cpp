#pragma once

#include "llama.h"
#include "llama-resource-leases.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

struct ggml_tensor;

// Physical KV cell span pinned for the lifetime of an async snapshot save.
struct llama_state_async_span {
    uint32_t strm    = 0;
    uint32_t cell_lo = 0;
    uint32_t cell_hi = 0; // exclusive
};

// Copies a sequence's tensor rows between host memory and the devices on a thread of its own, so the caller's thread decodes other sequences meanwhile: a restored sequence's rows from a state in host memory, a saved sequence's rows to one.
// The rows are in cells only that sequence holds. Nothing reads the restored ones and nothing writes the saved ones before wait() returns for it.
class llama_state_async {
public:
    using span_info = llama_state_async_span;

    // [ptr, ptr + size) of host memory and [offset, offset + size) of a tensor
    struct copy {
        ggml_tensor * tensor;
        uint8_t *     ptr;
        size_t        size;
        size_t        offset;
        size_t        rows = 1;
        size_t        tensor_stride = 0;
        size_t        data_stride = 0;
    };

    explicit llama_state_async(
            llama_snapshot_pin_table * pin_table   = nullptr,
            size_t                     byte_budget = LLAMA_SNAPSHOT_DEFAULT_BYTE_BUDGET,
            uint32_t                   max_saves   = LLAMA_SNAPSHOT_MAX_INFLIGHT_SAVES);
    ~llama_state_async();

    // Non-blocking capacity check for a background save against the bounded byte budget.
    llama_resource_fit query_save_capacity(size_t bytes) const noexcept;
    size_t             inflight_snapshot_bytes() const noexcept;
    size_t             snapshot_byte_budget() const noexcept;
    uint32_t           active_snapshot_saves() const noexcept;

    // Non-blocking submit: returns false without pinning or queuing when the snapshot budget is full.
    bool try_submit(llama_seq_id seq_id, const std::vector<copy> & copies, bool to_device,
                    bool split_rows = false, span_info span = {});

    // to_device: host memory is copied to the tensors (a restore) and is only read. Otherwise the tensors are copied to host memory (a save).
    // A copy with no list of device copies (ggml_backend_meta_tensor_ranges) is made here, on the caller's thread.
    void submit(llama_seq_id seq_id, const std::vector<copy> & copies, bool to_device,
                bool split_rows = false, span_info span = {});

    // seq_id == -1: any copy. A copy from spare rows no sequence holds (llama_context::state_seq_get_data_staged) has a
    // key of its own under -1, staged_key(), so a decode of the sequence does not wait for it.
    bool pending(llama_seq_id seq_id);
    void wait(llama_seq_id seq_id);

    static llama_seq_id staged_key(int32_t row) { return -2 - row; }

private:
    struct job {
        llama_seq_id             seq_id;
        bool                     to_device;
        bool                     packed_split = false;
        std::vector<copy>        copies;
        llama_snapshot_pin_lease pin_lease;
    };

    bool submit_impl(llama_seq_id seq_id, const std::vector<copy> & copies, bool to_device,
                     bool split_rows, span_info span, bool blocking);
    void run();

    // LLAMA_STATE_ASYNC_CHUNK_KIB: the bytes of one copy call, which is a batch of copies that follow each other or a part of a larger copy. A copy engine takes copies of one direction in the order they come, so a small copy of another stream waits for one chunk at most. 0: a job's copies are one call
    const size_t chunk;

    // Declared before worker so worker joins before snapshot leases are destroyed.
    llama_lease_book snapshot_leases;
    uint64_t         snapshot_op_seq = 0;

    std::mutex mutex;
    std::condition_variable cv;
    std::condition_variable cv_done;
    std::deque<job> jobs;
    std::map<llama_seq_id, uint32_t> n_pending;
    bool stop = false;
    std::thread worker;
};
