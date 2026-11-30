#pragma once

#include "llama.h"
#include "ggml-cpp.h"
#include "llama-resource-leases.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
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

    // Rows other sequences can move (write_tensor_now, read_tensor_now) are copied on the stream that decodes into them,
    // through pinned host memory that mirrors their ranges of the state. The caller's thread only queues them: the next
    // decode on that stream comes after them. The job submitted with them waits for them, copies a save's bytes to the
    // state and gives the pinned memory back for the next state. stream_of(parent, buffer): the backend whose stream
    // decodes into buffer, which is parent or, for a split tensor, the buffer of one of parent's ranks. A row with no such
    // stream, or no pinned memory, is copied on the caller's thread once sync has waited for the decodes queued.
    struct ordered;
    using stream_fn = std::function<ggml_backend_t(ggml_backend_buffer_t parent, ggml_backend_buffer_t buffer)>;
    std::shared_ptr<ordered> queue_ordered(const std::vector<copy> & copies, bool to_device, const stream_fn & stream_of,
            const std::function<void()> & sync);

    // Non-blocking capacity check for a background save against the bounded byte budget.
    llama_resource_fit query_save_capacity(size_t bytes) const noexcept;
    size_t             inflight_snapshot_bytes() const noexcept;
    size_t             snapshot_byte_budget() const noexcept;
    uint32_t           active_snapshot_saves() const noexcept;

    // Non-blocking submit: returns false without pinning or queuing when the snapshot budget is full.
    bool try_submit(llama_seq_id seq_id, const std::vector<copy> & copies, bool to_device,
                    bool split_rows = false, std::vector<ggml_backend_event_ptr> after = {},
                    std::shared_ptr<ordered> now = nullptr, span_info span = {});

    // to_device: host memory is copied to the tensors (a restore) and is only read. Otherwise the tensors are copied to host memory (a save).
    // A copy with no list of device copies (ggml_backend_meta_tensor_ranges) is made here, on the caller's thread.
    // after: the copies start once these events complete (llama_context::state_fence). The job owns them, so no later save records
    // over an event this thread still waits for. now: the rows queue_ordered queued for this state, finished first
    void submit(llama_seq_id seq_id, const std::vector<copy> & copies, bool to_device, bool split_rows = false,
            std::vector<ggml_backend_event_ptr> after = {}, std::shared_ptr<ordered> now = nullptr, span_info span = {});

    // seq_id == -1: any copy. A copy from spare rows no sequence holds (llama_context::state_seq_get_data_staged) has a
    // key of its own under -1, staged_key(), so a decode of the sequence does not wait for it.
    bool pending(llama_seq_id seq_id);
    void wait(llama_seq_id seq_id);
    void set_notify(void (*notify)(void *), void * user_data);

    static llama_seq_id staged_key(int32_t row) { return -2 - row; }

private:
    struct job {
        llama_seq_id                        seq_id;
        bool                                to_device;
        bool                                packed_split = false;
        std::vector<copy>                   copies;
        std::vector<ggml_backend_event_ptr> after;
        std::shared_ptr<ordered>            now;
        llama_snapshot_pin_lease            pin_lease;
    };

    bool submit_impl(llama_seq_id seq_id, const std::vector<copy> & copies, bool to_device,
                     bool split_rows, std::vector<ggml_backend_event_ptr> after,
                     std::shared_ptr<ordered> now, span_info span, bool blocking);
    void run();
    void finish(ordered & now);

    // pinned host memory of ordered copies, kept for the next ones
    ggml_backend_buffer_t pinned_take(ggml_backend_buffer_type_t buft, size_t size);
    std::mutex pinned_mutex;
    std::vector<ggml_backend_buffer_t> pinned_free;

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
    void (*notify)(void *) = nullptr;
    void * user_data = nullptr;
    bool notifying = false;
    bool stop = false;
    std::thread worker;
};

// A sequence's state laid out by one walk of its cells (llama_state_seq_plan_init): the parts of the state in wire
// order, metadata bytes kept here and tensor ranges to copy, so a copy writes the state without a second walk.
struct llama_state_seq_plan {
    struct part {
        ggml_tensor * tensor; // nullptr: the bytes meta[src, src + size)
        size_t        src;    // the offset in the tensor or in meta
        size_t        wire;   // the offset in the state
        size_t        size;
        bool          now;    // rows other sequences can move (write_tensor_now): copied before the call returns
    };

    const llama_context * ctx = nullptr;
    uint64_t              epoch = 0;
    llama_seq_id          seq_id = -1;
    llama_state_seq_flags flags = 0;
    size_t                n_bytes = 0;
    std::vector<uint8_t>  meta;
    std::vector<part>     parts;
    bool                  now = false; // a part is read before the copy returns
};
