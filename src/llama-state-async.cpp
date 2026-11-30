#include "llama-state-async.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>

static size_t llama_state_async_chunk() {
    return (size_t) ggml_env_int("LLAMA_STATE_ASYNC_CHUNK_KIB") * 1024;
}

llama_state_async::llama_state_async(
        llama_snapshot_pin_table * pin_table,
        size_t                     byte_budget,
        uint32_t                   max_saves) :
    chunk(llama_state_async_chunk()),
    snapshot_leases(/*domain_id=*/ 1u) {
    snapshot_leases.attach_pin_table(pin_table);
    if (auto tok = snapshot_leases.acquire_cold_growth_token()) {
        const uint32_t slots = std::max<uint32_t>(max_saves, 1u);
        snapshot_leases.configure_snapshot_budget_cold(*tok, byte_budget, slots);
        snapshot_leases.add_snapshot_slots_cold(*tok, slots);
    }
    worker = std::thread([this]() { run(); });
}

llama_state_async::~llama_state_async() {
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
    }
    cv.notify_all();
    cv_done.notify_all();
    worker.join();
    for (auto * buffer : pinned_free) {
        ggml_backend_buffer_free(buffer);
    }
}

llama_resource_fit llama_state_async::query_save_capacity(size_t bytes) const noexcept {
    return snapshot_leases.query_snapshot_capacity(bytes);
}

size_t llama_state_async::inflight_snapshot_bytes() const noexcept {
    return snapshot_leases.snapshot_inflight_bytes();
}

size_t llama_state_async::snapshot_byte_budget() const noexcept {
    return snapshot_leases.snapshot_byte_budget();
}

uint32_t llama_state_async::active_snapshot_saves() const noexcept {
    return snapshot_leases.snapshot_active_saves();
}

static constexpr size_t llama_state_read_scratch_bytes = 4*1024*1024;

struct llama_state_copy_plan {
    std::vector<llama_state_async::copy> & out;
    uint8_t * dst;
};

static void llama_state_plan_range(ggml_tensor * tensor, size_t offset, size_t size, size_t data_offset, void * userdata) {
    auto & p = *static_cast<llama_state_copy_plan *>(userdata);
    p.out.push_back({tensor, p.dst + data_offset, size, offset});
}

static bool llama_state_plan_split_rows(const llama_state_async::copy & c, std::vector<llama_state_async::copy> & out) {
    static const bool legacy = ggml_env_switch("GGML_TENSOR_N_STAGE_LEGACY");
    if (legacy) { return false; }
    llama_state_copy_plan plan = {out, c.ptr};
    return ggml_backend_meta_read_rows(c.tensor, c.offset, c.size,
            [](ggml_tensor * t, size_t start, size_t width, size_t rows, size_t pitch, size_t stride, size_t host, void * userdata) {
                auto & plan = *static_cast<llama_state_copy_plan *>(userdata);
                plan.out.push_back({t, plan.dst + host, width, start, rows, pitch, stride});
            }, &plan);
}

bool llama_state_async::try_submit(
        llama_seq_id                        seq_id,
        const std::vector<copy> &           copies,
        bool                                to_device,
        bool                                split_rows,
        std::vector<ggml_backend_event_ptr> after,
        std::shared_ptr<ordered>            now,
        span_info                           span) {
    return submit_impl(seq_id, copies, to_device, split_rows, std::move(after), std::move(now), span, /*blocking=*/ false);
}

void llama_state_async::submit(
        llama_seq_id                        seq_id,
        const std::vector<copy> &           copies,
        bool                                to_device,
        bool                                split_rows,
        std::vector<ggml_backend_event_ptr> after,
        std::shared_ptr<ordered>            now,
        span_info                           span) {
    submit_impl(seq_id, copies, to_device, split_rows, std::move(after), std::move(now), span, /*blocking=*/ true);
}

bool llama_state_async::submit_impl(
        llama_seq_id                        seq_id,
        const std::vector<copy> &           copies,
        bool                                to_device,
        bool                                split_rows,
        std::vector<ggml_backend_event_ptr> after,
        std::shared_ptr<ordered>            now,
        span_info                           span,
        bool                                blocking) {
    job next;
    next.seq_id    = seq_id;
    next.to_device = to_device;
    next.after     = std::move(after);
    next.now       = std::move(now);
    // copies with no list of device copies: one batched call here, which a split buffer makes as few copies per device
    std::vector<ggml_tensor *> tensors;
    std::vector<size_t>        offsets;
    std::vector<size_t>        sizes;
    std::vector<uint8_t *>     ptrs;
    for (const auto & c : copies) {
        llama_state_copy_plan p = {next.copies, c.ptr};
        if (ggml_backend_meta_tensor_ranges(c.tensor, c.offset, c.size, /*read =*/ !to_device, llama_state_plan_range, &p)) {
            continue;
        }
        if (split_rows && llama_state_plan_split_rows(c, next.copies)) {
            next.packed_split = true;
            continue;
        }
        tensors.push_back(c.tensor);
        offsets.push_back(c.offset);
        sizes.push_back(c.size);
        ptrs.push_back(c.ptr);
    }
    if (!tensors.empty()) {
        for (const auto & ev : next.after) {
            ggml_backend_event_synchronize(ev.get());
        }
        uint8_t * base = *std::min_element(ptrs.begin(), ptrs.end());
        std::vector<size_t> data_offsets(ptrs.size());
        for (size_t i = 0; i < ptrs.size(); ++i) {
            data_offsets[i] = ptrs[i] - base;
        }
        if (to_device) {
            ggml_backend_tensor_set_n(tensors.data(), base, offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
        } else {
            ggml_backend_tensor_get_n(tensors.data(), base, offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
        }
    }
    if (next.copies.empty() && !next.now) {
        return true;
    }

    size_t total_bytes = 0;
    if (!to_device) {
        for (const auto & c : next.copies) {
            total_bytes += c.size * std::max<size_t>(c.rows, 1u);
        }
    }

    {
        // counted once queued: a failed insert leaves neither a count no job takes back nor a job with no count
        std::unique_lock<std::mutex> lock(mutex);
        if (!to_device) {
            // Pin source span and reserve bounded background snapshot byte credit before queuing.
            std::optional<llama_snapshot_pin_lease> lease;
            while (true) {
                lease = snapshot_leases.try_pin_snapshot(
                        seq_id, span.strm, span.cell_lo, span.cell_hi, total_bytes, ++snapshot_op_seq, 1u);
                if (lease.has_value()) {
                    break;
                }
                if (!blocking || stop) {
                    lock.unlock();
                    if (next.now) {
                        finish(*next.now);
                        next.now.reset();
                    }
                    return false;
                }
                cv_done.wait(lock);
            }
            next.pin_lease = std::move(*lease);
        }
        const auto it = n_pending.try_emplace(seq_id, 0).first;
        try {
            jobs.push_back(std::move(next));
        } catch (...) {
            if (it->second == 0) {
                n_pending.erase(it);
            }
            throw;
        }
        it->second++;
    }
    cv.notify_one();
    return true;
}

void llama_state_async::set_notify(void (*callback)(void *), void * data) {
    std::lock_guard<std::mutex> lock(mutex);
    notify = callback;
    user_data = data;
}

bool llama_state_async::pending(llama_seq_id seq_id) {
    std::lock_guard<std::mutex> lock(mutex);
    return seq_id == -1 ? !n_pending.empty() || notifying : n_pending.count(seq_id) > 0;
}

void llama_state_async::wait(llama_seq_id seq_id) {
    std::unique_lock<std::mutex> lock(mutex);
    cv_done.wait(lock, [&]() { return seq_id == -1 ? n_pending.empty() && !notifying : n_pending.count(seq_id) == 0; });
}

struct llama_state_transfer_group {
    ggml_backend_buffer_t buffer;
    std::vector<const llama_state_async::copy *> copies;
};

using llama_state_transfer_groups = std::vector<llama_state_transfer_group>;

static ggml_backend_buffer_t llama_state_copy_buffer(const llama_state_async::copy & c) {
    return c.tensor->view_src ? c.tensor->view_src->buffer : c.tensor->buffer;
}

static ggml_backend_dev_t llama_state_copy_device(ggml_backend_buffer_t buffer) {
    return ggml_backend_buffer_is_host(buffer) ? nullptr : ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
}

static ggml_backend_dev_t llama_state_physical_device(ggml_backend_dev_t dev) {
    const auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg) {
        using physical_device_fn = ggml_backend_dev_t (*)(ggml_backend_dev_t);
        const auto physical_device = reinterpret_cast<physical_device_fn>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_physical_device"));
        if (physical_device) {
            return physical_device(dev);
        }
    }
    return dev;
}

// A CUDA event is a runtime handle: one thread may record it and another wait for it. Other backends' events share state
// with the backend that recorded them (Vulkan's command buffers, SYCL's queue), so their saves synchronize on this thread.
static bool llama_state_fence_device(ggml_backend_dev_t dev) {
    const auto is_cuda = [](ggml_backend_dev_t d) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
        return reg != nullptr && strcmp(ggml_backend_reg_name(reg), "CUDA") == 0;
    };
    if (dev == nullptr) {
        return false;
    }
    if (is_cuda(dev)) {
        return true;
    }
    // a meta device is made of registered devices: every one that is not the CPU is a CUDA device. Checked on each save,
    // since a backend can be loaded later
    const bool all_cuda = [&]() {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(d);
            if ((type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) && !is_cuda(d)) {
                return false;
            }
        }
        return true;
    }();
    return all_cuda && strncmp(ggml_backend_dev_name(dev), "Meta(", 5) == 0;
}

struct llama_state_transfer_stage {
    llama_state_transfer_stage(ggml_backend_dev_t device, size_t limit) {
        const auto buft = device ? ggml_backend_dev_host_buffer_type(device) : nullptr;
        buffer.reset(buft ? ggml_backend_buft_alloc_buffer(buft, 2*limit) : nullptr);
        if (buffer) {
            data = static_cast<uint8_t *>(ggml_backend_buffer_get_base(buffer.get()));
            if (ggml_backend_buffer_get_type(buffer.get()) == buft) {
                events[0].reset(ggml_backend_event_new(device));
                if (events[0]) {
                    events[1].reset(ggml_backend_event_new(device));
                }
            }
        } else {
            pageable.reset(new uint8_t[limit]);
            data = pageable.get();
        }
    }

    ggml_backend_t stream(ggml_backend_buffer_t buf) {
        const auto dev = llama_state_copy_device(buf);
        if (!dev || ggml_backend_buffer_get_type(buf) != ggml_backend_dev_buffer_type(dev)) {
            return nullptr;
        }
        auto it = streams.find(dev);
        if (it == streams.end()) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);
            ggml_backend_ptr backend(props.caps.async ? ggml_backend_dev_init(dev, nullptr) : nullptr);
            it = streams.emplace(dev, std::move(backend)).first;
        }
        return it->second.get();
    }

    ggml_backend_buffer_ptr buffer;
    ggml_backend_buffer_ptr device_buffer;
    std::unique_ptr<uint8_t[]> pageable;
    std::array<ggml_backend_event_ptr, 2> events;
    std::map<ggml_backend_dev_t, ggml_backend_ptr> streams;
    uint8_t * data;
};

static bool llama_state_transfer_canonical(const std::vector<llama_state_async::copy> & copies, size_t limit,
        llama_state_transfer_stage & stage, bool write) {
    const auto buffer = llama_state_copy_buffer(copies.front());
    const auto dev = llama_state_copy_device(buffer);
    const auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        return false;
    }
    using copy_rows_fn = bool (*)(ggml_backend_t, ggml_backend_buffer_t, void *, ggml_tensor * const *,
            const size_t *, const size_t *, const size_t *, size_t, size_t, size_t, bool);
    const auto copy_rows = reinterpret_cast<copy_rows_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_copy_split_rows"));
    if (!copy_rows) {
        return false;
    }

    struct run {
        size_t first, count;
        uint8_t * host;
        size_t rows, stride;
    };
    std::vector<run> runs;
    std::vector<ggml_tensor *> tensors;
    std::vector<size_t> offsets, widths, pitches;
    for (size_t i = 0; i < copies.size();) {
        const auto & first = copies[i];
        if (first.rows < 2 || first.data_stride > limit || first.size >= first.data_stride) {
            return false;
        }
        const size_t start = i;
        size_t width = 0;
        for (; i < copies.size() && width < first.data_stride; ++i) {
            const auto & c = copies[i];
            if (c.rows != first.rows || c.data_stride != first.data_stride || c.ptr != first.ptr + width ||
                    c.size > first.data_stride - width || c.tensor_stride != c.size) {
                return false;
            }
            tensors.push_back(c.tensor);
            offsets.push_back(c.offset);
            widths.push_back(c.size);
            pitches.push_back(c.tensor_stride);
            width += c.size;
        }
        if (width != first.data_stride) {
            return false;
        }
        runs.push_back({ start, i - start, first.ptr, first.rows, first.data_stride });
    }

    const auto stream = stage.stream(buffer);
    if (!stream || !copy_rows(stream, nullptr, nullptr, tensors.data(), nullptr, nullptr, nullptr, tensors.size(), 0, 0, write)) {
        return false;
    }
    if (!stage.device_buffer) {
        stage.device_buffer.reset(ggml_backend_buft_alloc_buffer(ggml_backend_buffer_get_type(buffer), limit));
        if (!stage.device_buffer) {
            return false;
        }
    }
    struct window {
        uint8_t * host = nullptr;
        size_t size = 0;
    };
    window pending[2];
    const bool pipelined = bool(stage.events[1]);
    size_t slot = 0;
    const auto drain = [&]() {
        auto & w = pending[slot];
        if (w.host) {
            ggml_backend_event_synchronize(stage.events[slot].get());
            if (!write) {
                memcpy(w.host, stage.data + slot*limit, w.size);
            }
            w.host = nullptr;
        }
    };

    // Assemble complete rows on the device to avoid crossing the host blob once per shard.
    for (const auto & r : runs) {
        for (size_t done = 0; done < r.rows;) {
            const size_t rows = std::min(r.rows - done, limit/r.stride);
            const size_t bytes = rows*r.stride;
            auto * host = r.host + done*r.stride;
            auto * scratch = pipelined ? stage.data + slot*limit : host;
            if (write && pipelined) {
                memcpy(scratch, host, bytes);
            }
            const size_t i = r.first;
            copy_rows(stream, stage.device_buffer.get(), scratch, tensors.data() + i, offsets.data() + i,
                    widths.data() + i, pitches.data() + i, r.count, rows, r.stride, write);
            if (pipelined) {
                ggml_backend_event_record(stage.events[slot].get(), stream);
                pending[slot] = { host, bytes };
                slot ^= 1;
                drain();
            } else {
                ggml_backend_synchronize(stream);
            }
            for (size_t j = i; j < i + r.count; ++j) {
                offsets[j] += rows*pitches[j];
            }
            done += rows;
        }
    }
    slot ^= 1;
    drain();
    return true;
}

template <bool write>
static void llama_state_transfer_split(const llama_state_transfer_groups & groups, size_t limit, llama_state_transfer_stage & stage) {
    constexpr size_t max_ranges = 16*1024;
    std::vector<ggml_tensor *> tensors;
    std::vector<size_t> offsets, sizes, host_offsets;
    struct piece {
        uint8_t * host;
        size_t start, width, rows, stride;
    };
    std::array<std::vector<piece>, 2> pieces;
    bool queued[2] = {};
    size_t slot = 0;
    size_t used = 0;
    ggml_backend_t stream = nullptr;

    const auto drain = [&](size_t index) {
        if (queued[index]) {
            ggml_backend_event_synchronize(stage.events[index].get());
            queued[index] = false;
        }
        if constexpr (!write) {
            const auto * data = stage.data + index*limit;
            for (const auto & p : pieces[index]) {
                if (p.rows == 1 || p.stride == p.width) {
                    memcpy(p.host, data + p.start, p.rows*p.width);
                } else {
                    for (size_t j = 0; j < p.rows; ++j) {
                        memcpy(p.host + j*p.stride, data + p.start + j*p.width, p.width);
                    }
                }
            }
            pieces[index].clear();
        }
    };

    const auto flush = [&]() {
        if (tensors.empty()) {
            return;
        }
        auto * scratch = stage.data + slot*limit;
        if (stream && (tensors.size() < 4 || used/tensors.size() >= 16*1024)) {
            for (size_t i = 0; i < tensors.size(); ++i) {
                if constexpr (write) {
                    ggml_backend_tensor_set_async(stream, tensors[i], scratch + host_offsets[i], offsets[i], sizes[i]);
                } else {
                    ggml_backend_tensor_get_async(stream, tensors[i], scratch + host_offsets[i], offsets[i], sizes[i]);
                }
            }
            ggml_backend_event_record(stage.events[slot].get(), stream);
            queued[slot] = true;
            slot ^= 1;
            drain(slot);
        } else {
            // Keep fragmented ranges on the batched buffer hooks.
            drain(slot ^ 1);
            if constexpr (write) {
                ggml_backend_tensor_set_n(tensors.data(), scratch, offsets.data(), sizes.data(), host_offsets.data(), tensors.size());
            } else {
                ggml_backend_tensor_get_n(tensors.data(), scratch, offsets.data(), sizes.data(), host_offsets.data(), tensors.size());
                drain(slot);
            }
        }
        tensors.clear();
        offsets.clear();
        sizes.clear();
        host_offsets.clear();
        used = 0;
    };
    for (const auto & g : groups) {
        stream = stage.events[1] ? stage.stream(g.buffer) : nullptr;
        for (const auto * c : g.copies) {
            if (c->size == 0) {
                continue;
            }
            if (c->size > limit) {
                flush();
                for (size_t r = 0; r < c->rows; ++r) {
                    const size_t pos = c->offset + r*c->tensor_stride;
                    uint8_t * host = c->ptr + r*c->data_stride;
                    for (size_t done = 0; done < c->size; done += limit) {
                        const size_t n = std::min(limit, c->size - done);
                        if constexpr (write) {
                            memcpy(stage.data + slot*limit, host + done, n);
                        } else {
                            pieces[slot].push_back({host + done, 0, n, 1, 0});
                        }
                        tensors.push_back(c->tensor);
                        offsets.push_back(pos + done);
                        sizes.push_back(n);
                        host_offsets.push_back(0);
                        used = n;
                        flush();
                    }
                }
                continue;
            }
            const bool contiguous = c->rows == 1 || c->tensor_stride == c->size;
            const auto add = [&](size_t row, size_t n, size_t start) {
                tensors.push_back(c->tensor);
                offsets.push_back(c->offset + row*c->tensor_stride);
                sizes.push_back(n*c->size);
                host_offsets.push_back(start);
            };
            for (size_t r = 0; r < c->rows;) {
                const size_t ranges = max_ranges - tensors.size();
                const size_t n = ranges ? std::min({ c->rows - r, (limit - used)/c->size,
                        contiguous ? c->rows - r : ranges }) : 0;
                if (n == 0) {
                    flush();
                    continue;
                }
                uint8_t * host = c->ptr + r*c->data_stride;
                if constexpr (write) {
                    auto * scratch = stage.data + slot*limit;
                    if (n == 1 || c->data_stride == c->size) {
                        memcpy(scratch + used, host, n*c->size);
                    } else {
                        for (size_t j = 0; j < n; ++j) {
                            memcpy(scratch + used + j*c->size, host + j*c->data_stride, c->size);
                        }
                    }
                } else {
                    pieces[slot].push_back({ host, used, c->size, n, c->data_stride });
                }
                if (contiguous) {
                    add(r, n, used);
                } else {
                    for (size_t j = 0; j < n; ++j) {
                        add(r + j, 1, used + j*c->size);
                    }
                }
                used += n*c->size;
                r += n;
            }
        }
        flush();
    }
    drain(slot ^ 1);
}

class llama_state_transfer_lane {
public:
    llama_state_transfer_lane(ggml_backend_dev_t dev, size_t limit, bool background) : dev(dev), limit(limit) {
        if (background) {
            worker = std::thread([this]() { run(); });
        }
    }

    ~llama_state_transfer_lane() {
        if (!worker.joinable()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_one();
        worker.join();
    }

    void start(const llama_state_transfer_groups & groups, bool write) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            pending = &groups;
            to_device = write;
        }
        cv.notify_one();
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [this]() { return !pending; });
    }

    bool background() const { return worker.joinable(); }

    void transfer(const llama_state_transfer_groups & groups, bool write, const std::vector<llama_state_async::copy> * canonical = nullptr) {
        if (!stage) {
            stage = std::make_unique<llama_state_transfer_stage>(dev, limit);
        }
        if (canonical && llama_state_transfer_canonical(*canonical, limit, *stage, write)) {
            return;
        }
        if (write) {
            llama_state_transfer_split<true>(groups, limit, *stage);
        } else {
            llama_state_transfer_split<false>(groups, limit, *stage);
        }
    }

private:
    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        while (true) {
            cv.wait(lock, [this]() { return stop || pending; });
            if (!pending) {
                return;
            }
            const auto & groups = *pending;
            const bool write = to_device;
            lock.unlock();

            transfer(groups, write);

            lock.lock();
            pending = nullptr;
            cv.notify_all();
        }
    }

    ggml_backend_dev_t dev;
    size_t limit;
    std::unique_ptr<llama_state_transfer_stage> stage;
    std::mutex mutex;
    std::condition_variable cv;
    const llama_state_transfer_groups * pending = nullptr;
    bool to_device = false;
    bool stop = false;
    std::thread worker;
};

using llama_state_transfer_lanes = std::map<ggml_backend_dev_t, std::unique_ptr<llama_state_transfer_lane>>;

static void llama_state_dispatch_lanes(llama_state_transfer_lanes & lanes, const std::vector<llama_state_async::copy> & copies,
        size_t limit, bool write) {
    llama_state_transfer_groups groups;
    for (const auto & c : copies) {
        const auto buffer = llama_state_copy_buffer(c);
        auto it = std::find_if(groups.begin(), groups.end(), [&](const llama_state_transfer_group & g) { return g.buffer == buffer; });
        if (it == groups.end()) {
            groups.push_back({ buffer, {} });
            it = groups.end() - 1;
        }
        it->copies.push_back(&c);
    }

    std::map<ggml_backend_dev_t, llama_state_transfer_groups> by_device;
    for (auto & g : groups) {
        const auto dev = llama_state_physical_device(llama_state_copy_device(g.buffer));
        by_device[dev].push_back(std::move(g));
    }

    llama_state_transfer_lane * primary = nullptr;
    const llama_state_transfer_groups * primary_batch = nullptr;
    for (const auto & [dev, batch] : by_device) {
        const bool background = !lanes.empty();
        auto & lane = lanes[dev];
        if (!lane) {
            lane = std::make_unique<llama_state_transfer_lane>(dev, limit, background);
        }
        if (lane->background()) {
            lane->start(batch, write);
        } else {
            primary = lane.get();
            primary_batch = &batch;
        }
    }
    if (primary) {
        primary->transfer(*primary_batch, write, by_device.size() == 1 ? &copies : nullptr);
    }
    // The FIFO job owns its plan until every lane has finished, including host scatter.
    for (const auto & entry : by_device) {
        auto & lane = lanes.at(entry.first);
        if (lane->background()) {
            lane->wait();
        }
    }
}

static bool llama_state_spans_devices(const std::vector<llama_state_async::copy> & copies) {
    const auto first = llama_state_copy_device(llama_state_copy_buffer(copies.front()));
    return std::any_of(copies.begin() + 1, copies.end(), [first](const llama_state_async::copy & c) {
        return llama_state_copy_device(llama_state_copy_buffer(c)) != first;
    });
}

struct llama_state_async::ordered {
    // [host, host + size) of the state, at pinned in the pinned memory
    struct span {
        uint8_t * host;
        uint8_t * pinned;
        size_t    size;
    };
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<span> spans;
    std::vector<ggml_backend_event_ptr> events;
    bool to_device = false;
};

// One thread copies memory at about 10 GB/s, and the hot rows of one sequence are up to about 0.8 GB: a restore copies
// them here on the thread that decodes, so the copy is split over a few threads.
static void llama_state_copy_spans(const std::vector<llama_state_async::ordered::span> & spans, bool to_pinned) {
    size_t total = 0;
    for (const auto & s : spans) {
        total += s.size;
    }
    constexpr size_t per_thread = 64*1024*1024;
    const size_t n_threads = std::max<size_t>(1, std::min<size_t>({ 8, std::thread::hardware_concurrency(), total/per_thread }));
    const size_t part = (total + n_threads - 1)/n_threads;
    const auto copy_part = [&spans, to_pinned](size_t begin, size_t end) {
        size_t at = 0;
        for (const auto & s : spans) {
            const size_t first = std::max(begin, at);
            const size_t last  = std::min(end, at + s.size);
            if (first < last) {
                const size_t skip = first - at;
                if (to_pinned) {
                    memcpy(s.pinned + skip, s.host + skip, last - first);
                } else {
                    memcpy(s.host + skip, s.pinned + skip, last - first);
                }
            }
            at += s.size;
            if (at >= end) {
                break;
            }
        }
    };
    std::vector<std::thread> threads;
    for (size_t t = 1; t < n_threads; ++t) {
        threads.emplace_back(copy_part, t*part, std::min(total, (t + 1)*part));
    }
    copy_part(0, std::min(total, part));
    for (auto & t : threads) {
        t.join();
    }
}

ggml_backend_buffer_t llama_state_async::pinned_take(ggml_backend_buffer_type_t buft, size_t size) {
    {
        std::lock_guard<std::mutex> lock(pinned_mutex);
        auto best = pinned_free.end();
        for (auto it = pinned_free.begin(); it != pinned_free.end(); ++it) {
            const size_t have = ggml_backend_buffer_get_size(*it);
            if (ggml_backend_buffer_get_type(*it) == buft && have >= size &&
                    (best == pinned_free.end() || have < ggml_backend_buffer_get_size(*best))) {
                best = it;
            }
        }
        if (best != pinned_free.end()) {
            auto * buffer = *best;
            pinned_free.erase(best);
            return buffer;
        }
        // none is large enough: the idle ones are given back, so the pinned memory kept is what the states in flight hold
        for (auto * buffer : pinned_free) {
            ggml_backend_buffer_free(buffer);
        }
        pinned_free.clear();
    }
    // Pinning memory takes long: the size is rounded up so the states that follow, of about the same size, reuse it.
    constexpr size_t granule = 64*1024*1024;
    auto * buffer = ggml_backend_buft_alloc_buffer(buft, (size + granule - 1)/granule*granule);
    if (buffer && ggml_backend_buffer_get_type(buffer) != buft) {
        // the host buffer type fell back to memory that is not pinned
        ggml_backend_buffer_free(buffer);
        buffer = nullptr;
    }
    return buffer;
}

std::shared_ptr<llama_state_async::ordered> llama_state_async::queue_ordered(
        const std::vector<copy> & copies, bool to_device, const stream_fn & stream_of, const std::function<void()> & sync) {
    std::vector<copy> sorted;
    sorted.reserve(copies.size());
    for (const auto & c : copies) {
        if (c.size > 0) {
            sorted.push_back(c);
        }
    }
    if (sorted.empty()) {
        return nullptr;
    }
    std::sort(sorted.begin(), sorted.end(), [](const copy & a, const copy & b) { return a.ptr < b.ptr; });

    // ranges adjacent in the state are one span, copied to or from the pinned memory at once
    auto now = std::make_shared<ordered>();
    now->to_device = to_device;
    size_t total = 0;
    for (const auto & c : sorted) {
        if (!now->spans.empty() && now->spans.back().host + now->spans.back().size == c.ptr) {
            now->spans.back().size += c.size;
        } else {
            now->spans.push_back({ c.ptr, nullptr, c.size });
        }
        total += c.size;
    }

    ggml_backend_buffer_type_t buft = nullptr;
    for (const auto & c : sorted) {
        const auto dev = llama_state_copy_device(llama_state_copy_buffer(c));
        if (dev && (buft = ggml_backend_dev_host_buffer_type(dev))) {
            break;
        }
    }
    // a copy made here waits for the decodes queued, which can move its rows
    bool synced = false;
    const auto sync_once = [&]() {
        if (!synced) {
            sync();
            synced = true;
        }
    };

    // The stream that decodes into a buffer, if the job's thread can wait for its events (llama_state_fence_device), and
    // its batched copy. Two ranks of a split can share a device, so the stream goes with the buffer.
    struct device_stream {
        ggml_backend_t backend = nullptr;
        ggml_backend_tensor_copy_n_async_t copy_n = nullptr;
    };
    std::map<ggml_backend_buffer_t, device_stream> streams;
    const auto stream = [&](ggml_backend_buffer_t parent, ggml_backend_buffer_t buffer) -> device_stream {
        auto it = streams.find(buffer);
        if (it == streams.end()) {
            const auto dev = llama_state_copy_device(buffer);
            device_stream ds;
            bool fenced = dev && ggml_backend_buffer_get_type(buffer) == ggml_backend_dev_buffer_type(dev) &&
                    llama_state_fence_device(dev);
            if (fenced) {
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                fenced = props.caps.async && props.caps.events;
            }
            if (fenced) {
                ds.backend = stream_of(parent, buffer);
                // the batched copy addresses the pinned memory itself, so it has to be this device's host memory
                if (ds.backend && ggml_backend_dev_host_buffer_type(dev) == buft) {
                    ds.copy_n = reinterpret_cast<ggml_backend_tensor_copy_n_async_t>(ggml_backend_reg_get_proc_address(
                            ggml_backend_dev_backend_reg(dev), "ggml_backend_tensor_copy_n_async"));
                }
            }
            it = streams.emplace(buffer, ds).first;
        }
        return it->second;
    };

    // the pieces the devices copy, a split tensor's one for each rank, at their place in the state
    struct piece {
        copy                  c;
        ggml_backend_buffer_t parent;
        size_t                span;
    };
    std::vector<piece> pieces;
    std::vector<copy> parts;
    size_t span = 0;
    for (const auto & c : sorted) {
        while (c.ptr >= now->spans[span].host + now->spans[span].size) {
            ++span;
        }
        parts.clear();
        llama_state_copy_plan p = { parts, c.ptr };
        if (!ggml_backend_meta_tensor_ranges(c.tensor, c.offset, c.size, /*read =*/ !to_device, llama_state_plan_range, &p) &&
                !llama_state_plan_split_rows(c, parts)) {
            parts.push_back(c);
        }
        for (const auto & d : parts) {
            pieces.push_back({ d, llama_state_copy_buffer(c), span });
        }
    }

    // A stream with a batched copy takes all its pieces in one call: a scattered hot ring is thousands of pieces, which
    // one call each would hold this thread a few microseconds apiece. Its scratch follows the state in the pinned memory.
    struct batch {
        device_stream ds;
        std::vector<size_t> pieces;
    };
    std::vector<batch> batches;
    std::vector<size_t> singles;
    for (size_t i = 0; i < pieces.size(); ++i) {
        const auto ds = stream(pieces[i].parent, llama_state_copy_buffer(pieces[i].c));
        if (!ds.copy_n) {
            singles.push_back(i);
            continue;
        }
        auto it = std::find_if(batches.begin(), batches.end(), [&](const batch & b) { return b.ds.backend == ds.backend; });
        if (it == batches.end()) {
            batches.push_back({ ds, {} });
            it = batches.end() - 1;
        }
        it->pieces.push_back(i);
    }
    constexpr size_t scratch_align = 64;
    const size_t state_bytes   = (total + scratch_align - 1)/scratch_align*scratch_align;
    const size_t scratch_bytes = (pieces.size() - singles.size())*sizeof(ggml_backend_tensor_copy_2d);

    now->buffer = buft ? pinned_take(buft, state_bytes + scratch_bytes) : nullptr;
    if (!now->buffer) {
        // tensors in host memory, or no pinned memory: the copies are made here
        sync_once();
        for (const auto & c : sorted) {
            if (to_device) {
                ggml_backend_tensor_set(c.tensor, c.ptr, c.offset, c.size);
            } else {
                ggml_backend_tensor_get(c.tensor, c.ptr, c.offset, c.size);
            }
        }
        return nullptr;
    }
    auto * base   = static_cast<uint8_t *>(ggml_backend_buffer_get_base(now->buffer));
    auto * pinned = base;
    for (auto & s : now->spans) {
        s.pinned = pinned;
        pinned  += s.size;
    }
    if (to_device) {
        llama_state_copy_spans(now->spans, /*to_pinned =*/ true);
    }
    const auto at_pinned = [&](const piece & p) {
        const auto & s = now->spans[p.span];
        return s.pinned + (p.c.ptr - s.host);
    };

    std::vector<ggml_backend_t> used;
    const auto use = [&](ggml_backend_t backend) {
        if (std::find(used.begin(), used.end(), backend) == used.end()) {
            used.push_back(backend);
        }
    };
    const auto single = [&](ggml_backend_t backend, const piece & p) {
        const auto & d = p.c;
        uint8_t * ptr = at_pinned(p);
        if (backend) {
            if (to_device) {
                ggml_backend_tensor_set_2d_async(backend, d.tensor, ptr, d.offset, d.size, d.rows, d.tensor_stride, d.data_stride);
            } else {
                ggml_backend_tensor_get_2d_async(backend, d.tensor, ptr, d.offset, d.size, d.rows, d.tensor_stride, d.data_stride);
            }
            use(backend);
            return;
        }
        sync_once();
        if (to_device) {
            ggml_backend_tensor_set_2d(d.tensor, ptr, d.offset, d.size, d.rows, d.tensor_stride, d.data_stride);
        } else {
            ggml_backend_tensor_get_2d(d.tensor, ptr, d.offset, d.size, d.rows, d.tensor_stride, d.data_stride);
        }
    };
    for (const size_t i : singles) {
        single(stream(pieces[i].parent, llama_state_copy_buffer(pieces[i].c)).backend, pieces[i]);
    }
    auto * scratch = base + state_bytes;
    std::vector<ggml_backend_tensor_copy_2d> list;
    for (const auto & b : batches) {
        list.clear();
        for (const size_t i : b.pieces) {
            const auto & d = pieces[i].c;
            list.push_back({ d.tensor, at_pinned(pieces[i]), d.offset, d.size, d.rows, d.tensor_stride, d.data_stride });
        }
        if (b.ds.copy_n(b.ds.backend, list.data(), list.size(), to_device, scratch)) {
            use(b.ds.backend);
        } else {
            for (const size_t i : b.pieces) {
                single(b.ds.backend, pieces[i]);
            }
        }
        scratch += list.size()*sizeof(ggml_backend_tensor_copy_2d);
    }
    for (auto * backend : used) {
        ggml_backend_event_ptr event(ggml_backend_event_new(ggml_backend_get_device(backend)));
        ggml_backend_event_record(event.get(), backend);
        now->events.push_back(std::move(event));
    }
    return now;
}

void llama_state_async::finish(ordered & now) {
    for (auto & event : now.events) {
        ggml_backend_event_synchronize(event.get());
    }
    now.events.clear();
    if (!now.to_device) {
        llama_state_copy_spans(now.spans, /*to_pinned =*/ false);
    }
    std::lock_guard<std::mutex> lock(pinned_mutex);
    pinned_free.push_back(now.buffer);
    now.buffer = nullptr;
}

void llama_state_async::run() {
    static const bool batched = !ggml_env_switch("GGML_TENSOR_N_STAGE_LEGACY");
    const size_t limit = chunk ? std::min(chunk, llama_state_read_scratch_bytes) : llama_state_read_scratch_bytes;
    llama_state_transfer_lanes lanes;
    std::unique_lock<std::mutex> lock(mutex);
    while (true) {
        cv.wait(lock, [this]() { return stop || !jobs.empty(); });
        if (jobs.empty()) {
            return;
        }
        job cur = std::move(jobs.front());
        jobs.pop_front();
        lock.unlock();

        for (const auto & ev : cur.after) {
            ggml_backend_event_synchronize(ev.get());
        }
        cur.after.clear();

        if (!cur.to_device && cur.pin_lease.active()) {
            snapshot_leases.begin_snapshot_d2h(cur.pin_lease);
        }

        // Tests hold the first copy in each direction until the slot has been cancelled.
        if (const char * fifo = std::getenv(cur.to_device ? "LLAMA_TEST_STATE_RESTORE_HOLD" : "LLAMA_TEST_STATE_SAVE_HOLD");
                fifo && cur.seq_id >= 0) {
            static std::atomic_flag held_save = ATOMIC_FLAG_INIT;
            static std::atomic_flag held_restore = ATOMIC_FLAG_INIT;
            if (!(cur.to_device ? held_restore : held_save).test_and_set()) {
                std::ofstream(std::string(fifo) + ".held") << cur.seq_id << '\n';
                std::ifstream(fifo).get();
            }
        }

        if (cur.now) {
            finish(*cur.now);
            cur.now.reset();
        }
        // Bound background D2H transfer quantum so saves cannot saturate PCIe against Q8 allreduce.
        const size_t save_chunk = chunk > 0
            ? std::min(chunk, LLAMA_SNAPSHOT_MAX_CHUNK_BYTES)
            : LLAMA_SNAPSHOT_MAX_CHUNK_BYTES;
        const size_t split_limit = cur.to_device ? limit : std::min(limit, save_chunk);
        if (cur.packed_split || (batched && !cur.copies.empty() && llama_state_spans_devices(cur.copies))) {
            llama_state_dispatch_lanes(lanes, cur.copies, split_limit, cur.to_device);
        } else {
            const size_t batch_chunk = cur.to_device ? chunk : save_chunk;
            // Batch consecutive copies up to the copy budget.
            std::vector<ggml_tensor *> tensors;
            std::vector<size_t> offsets, sizes, data_offsets;
            for (size_t i = 0; i < cur.copies.size();) {
                size_t n_batch = 0;
                size_t bytes = 0;
                uint8_t * base = cur.copies[i].ptr;
                while (batched && i + n_batch < cur.copies.size()) {
                    const auto & c = cur.copies[i + n_batch];
                    if (batch_chunk > 0 && c.size > batch_chunk - bytes) {
                        break;
                    }
                    base = std::min(base, c.ptr);
                    bytes += c.size;
                    n_batch++;
                }
                if (n_batch > 1) {
                    tensors.clear();
                    offsets.clear();
                    sizes.clear();
                    data_offsets.clear();
                    for (size_t j = i; j < i + n_batch; ++j) {
                        const auto & c = cur.copies[j];
                        tensors.push_back(c.tensor);
                        offsets.push_back(c.offset);
                        sizes.push_back(c.size);
                        data_offsets.push_back(c.ptr - base);
                    }
                    if (cur.to_device) {
                        ggml_backend_tensor_set_n(tensors.data(), base, offsets.data(), sizes.data(), data_offsets.data(), n_batch);
                    } else {
                        ggml_backend_tensor_get_n(tensors.data(), base, offsets.data(), sizes.data(), data_offsets.data(), n_batch);
                    }
                    i += n_batch;
                    continue;
                }
                const auto & c = cur.copies[i++];
                for (size_t done = 0; done < c.size;) {
                    const size_t n = batch_chunk > 0 ? std::min(batch_chunk, c.size - done) : c.size - done;
                    if (cur.to_device) {
                        ggml_backend_tensor_set(c.tensor, c.ptr + done, c.offset + done, n);
                    } else {
                        ggml_backend_tensor_get(c.tensor, c.ptr + done, c.offset + done, n);
                    }
                    done += n;
                }
            }
        }

        if (!cur.to_device && cur.pin_lease.active()) {
            const auto receipt = llama_backend_publisher::make(
                    cur.pin_lease.target(), llama_backend_fact::snapshot_copy_done, 1u);
            snapshot_leases.observe(receipt);
            cur.pin_lease.release();
        }

        lock.lock();
        const auto it = n_pending.find(cur.seq_id);
        const bool done = --it->second == 0;
        if (done) {
            n_pending.erase(it);
        }
        cv_done.notify_all();
        if (done && cur.seq_id >= 0 && notify) {
            notifying = true;
            const auto callback = notify;
            auto * data = user_data;
            lock.unlock();
            callback(data);
            lock.lock();
            notifying = false;
            cv_done.notify_all();
        }
    }
}

//
// llama_context
//

// the first bytes of a sequence state: io_magic of llama-context.cpp
static constexpr uint32_t io_magic = 0xaf143cd8;

// A sequence state in host memory, read as llama_io_read_host of llama-context.cpp reads it. The tensor reads are kept as a list and not copied.
class llama_io_read_listed : public llama_io_read_i {
public:
    llama_io_read_listed(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    void read(void * dst, size_t size) override {
        memcpy(dst, take(size), size);
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // the copy to the device only reads these bytes
        copies.push_back({ tensor, const_cast<uint8_t *>(take(size)), size, offset });
    }

    void read_tensor_now(ggml_tensor * tensor, size_t offset, size_t size) override {
        // queued on the devices' decode streams before the call returns (llama_state_async::queue_ordered)
        now.push_back({ tensor, const_cast<uint8_t *>(take(size)), size, offset });
    }

    size_t n_bytes() override {
        return size_read;
    }

    bool defers_tensors() const override { return true; }

    std::vector<llama_state_async::copy> copies;
    std::vector<llama_state_async::copy> now;

private:
    const uint8_t * take(size_t size) {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        const uint8_t * res = ptr;
        ptr       += size;
        size_read += size;
        buf_size  -= size;
        return res;
    }

    const uint8_t * ptr;
    size_t buf_size  = 0;
    size_t size_read = 0;
};

// A sequence state written to host memory as llama_io_write_host of llama-context.cpp writes it. The tensor writes are kept as a list and not copied.
class llama_io_write_listed : public llama_io_write_i {
public:
    llama_io_write_listed(uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    void write(const void * src, size_t size) override {
        memcpy(take(size), src, size);
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        copies.push_back({ tensor, take(size), size, offset });
    }

    void write_tensor_now(ggml_tensor * tensor, size_t offset, size_t size) override {
        // queued on the devices' decode streams before the call returns (llama_state_async::queue_ordered)
        now.push_back({ tensor, take(size), size, offset });
    }

    size_t n_bytes() override {
        return size_written;
    }

    bool defers_tensors() const override { return true; }

    std::vector<llama_state_async::copy> copies;
    std::vector<llama_state_async::copy> now;

private:
    uint8_t * take(size_t size) {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        uint8_t * res = ptr;
        ptr          += size;
        size_written += size;
        buf_size     -= size;
        return res;
    }

    uint8_t * ptr;
    size_t buf_size     = 0;
    size_t size_written = 0;
};

// A sequence state laid out as llama_io_write_listed writes it, with no state to write to: the metadata bytes and the
// tensor ranges are kept in the plan, at their offsets in the state.
class llama_io_write_plan : public llama_io_write_i {
public:
    explicit llama_io_write_plan(llama_state_seq_plan & plan) : plan(plan) {}

    void write(const void * src, size_t size) override {
        auto & parts = plan.parts;
        if (!parts.empty() && parts.back().tensor == nullptr) {
            parts.back().size += size;
        } else {
            parts.push_back({ nullptr, plan.meta.size(), plan.n_bytes, size, false });
        }
        const auto * p = static_cast<const uint8_t *>(src);
        plan.meta.insert(plan.meta.end(), p, p + size);
        plan.n_bytes += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        add(tensor, offset, size, false);
    }

    void write_tensor_now(ggml_tensor * tensor, size_t offset, size_t size) override {
        add(tensor, offset, size, true);
    }

    size_t n_bytes() override {
        return plan.n_bytes;
    }

    bool defers_tensors() const override { return true; }

private:
    void add(ggml_tensor * tensor, size_t offset, size_t size, bool now) {
        plan.parts.push_back({ tensor, offset, plan.n_bytes, size, now });
        plan.n_bytes += size;
        plan.now = plan.now || (now && size > 0);
    }

    llama_state_seq_plan & plan;
};

std::unique_ptr<llama_state_seq_plan> llama_context::state_seq_plan(llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        LLAMA_LOG_ERROR("%s: a state on the device has no plan\n", __func__);
        return nullptr;
    }

    // an update moves cells: the plan lays them out after it
    if (memory_update(false)) {
        synchronize();
    }

    auto plan = std::make_unique<llama_state_seq_plan>();
    plan->ctx    = this;
    plan->seq_id = seq_id;
    plan->flags  = flags;
    llama_io_write_plan io(*plan);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id,   sizeof(seq_id));

        // waits for an earlier copy of the sequence, then lays out its cells
        state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error planning state: %s\n", __func__, err.what());
        return nullptr;
    }
    plan->epoch = state_epoch;
    return plan;
}

size_t llama_context::state_seq_get_data_plan(const llama_state_seq_plan & plan, uint8_t * dst, size_t size, bool async) {
    state_seq_copies = 0;
    if (plan.ctx != this || plan.epoch != state_epoch) {
        LLAMA_LOG_ERROR("%s: error saving state: the plan of sequence %d is out of date\n", __func__, plan.seq_id);
        return 0;
    }
    if (size < plan.n_bytes) {
        LLAMA_LOG_ERROR("%s: error saving state: unexpectedly reached end of buffer\n", __func__);
        return 0;
    }

    // a failure returns 0 before anything is queued, so a caller can wait for the copies it queued earlier
    try {
        std::vector<llama_state_async::copy> copies;
        std::vector<llama_state_async::copy> now;
        copies.reserve(plan.parts.size());
        for (const auto & p : plan.parts) {
            uint8_t * at = dst + p.wire;
            if (p.tensor == nullptr) {
                memcpy(at, plan.meta.data() + p.src, p.size);
            } else if (async && p.now) {
                now.push_back({ p.tensor, at, p.size, p.src });
            } else {
                copies.push_back({ p.tensor, at, p.size, p.src });
            }
        }

        if (!async) {
            // one batched read, as llama_io_write_host
            std::vector<const ggml_tensor *> tensors;
            std::vector<size_t> offsets, sizes, data_offsets;
            tensors.reserve(copies.size());
            offsets.reserve(copies.size());
            sizes.reserve(copies.size());
            data_offsets.reserve(copies.size());
            for (const auto & c : copies) {
                tensors.push_back(c.tensor);
                offsets.push_back(c.offset);
                sizes.push_back(c.size);
                data_offsets.push_back(c.ptr - dst);
            }
            if (!copies.empty()) {
                ggml_backend_tensor_get_n(tensors.data(), dst, offsets.data(), sizes.data(), data_offsets.data(), copies.size());
            }
            state_seq_copies = copies.size();
            return plan.n_bytes;
        }

        std::vector<ggml_backend_event_ptr> after;
        if (!state_fence(copies, after)) {
            synchronize();
        }
        if (!state_async) {
            state_async = std::make_unique<llama_state_async>(&snapshot_pin_table);
        }
        llama_state_async::span_info span;
        const llama_kv_cache * kv_pin = nullptr;
        if (const auto * kv = dynamic_cast<const llama_kv_cache *>(memory.get())) {
            kv_pin = kv;
        } else if (const auto * kv_iswa = dynamic_cast<const llama_kv_cache_iswa *>(memory.get())) {
            kv_pin = kv_iswa->get_swa();
        } else if (const auto * hyb = dynamic_cast<const llama_memory_hybrid *>(memory.get())) {
            kv_pin = hyb->get_mem_attn();
        } else if (const auto * hyb_iswa = dynamic_cast<const llama_memory_hybrid_iswa *>(memory.get())) {
            kv_pin = hyb_iswa->get_mem_attn()->get_swa();
        }
        if (kv_pin != nullptr && plan.seq_id >= 0) {
            const auto & cells = kv_pin->get_cells(plan.seq_id);
            span.strm = kv_pin->get_stream(plan.seq_id);
            uint32_t lo = cells.size();
            uint32_t hi = 0;
            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.is_empty(i) && cells.seq_has(i, plan.seq_id)) {
                    lo = std::min(lo, i);
                    hi = std::max(hi, i + 1);
                }
            }
            if (lo < hi) {
                span.cell_lo = lo;
                span.cell_hi = hi;
            }
        }
        // the rows other sequences can move are queued on the decode streams ahead of the next decode
        auto queued = state_queue_ordered(now, /*to_device =*/ false);
        state_async->submit(plan.seq_id, copies, /*to_device =*/ false, !(plan.flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY), std::move(after),
                std::move(queued), span);
        state_seq_copies = copies.size();
        return plan.n_bytes;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        state_seq_copies = 0;
        return 0;
    }
}

bool llama_context::state_fence(const std::vector<llama_state_async::copy> & copies, std::vector<ggml_backend_event_ptr> & events) {
    events.clear();
    std::vector<std::pair<ggml_backend_dev_t, ggml_backend_t>> devs;
    for (const auto & c : copies) {
        const auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(llama_state_copy_buffer(c)));
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        if (std::none_of(devs.begin(), devs.end(), [dev](const auto & d) { return d.first == dev; })) {
            ggml_backend_t backend = dev && llama_state_fence_device(dev) ? backend_from_dev(dev) : nullptr;
            if (backend == nullptr) {
                return false;
            }
            devs.emplace_back(dev, backend);
        }
    }
    // one event per job, made before any is recorded: a failure after a record would free an event still to be signaled
    events.reserve(devs.size());
    for (const auto & d : devs) {
        events.emplace_back(ggml_backend_event_new(d.first));
        if (!events.back()) {
            events.clear();
            return false;
        }
    }
    for (size_t i = 0; i < devs.size(); ++i) {
        ggml_backend_event_record(events[i].get(), devs[i].second);
    }
    return true;
}

size_t llama_context::state_seq_get_data_async(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // the tensor data of such a state stays on the device: no copy to host memory to take off this thread. Its copies run
        // on other streams than decode's, so decode is complete first
        synchronize();
        return state_seq_get_data(seq_id, dst, size, flags);
    }

    if (memory_update(false)) {
        synchronize();
    }

    llama_io_write_listed io(dst, size);
    state_seq_copies = 0;
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id,   sizeof(seq_id));

        // waits for an earlier copy of the sequence, then writes where its cells are
        state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }

    std::vector<ggml_backend_event_ptr> after;
    if (!state_fence(io.copies, after)) {
        synchronize();
    }
    if (!state_async) {
        state_async = std::make_unique<llama_state_async>(&snapshot_pin_table);
    }

    // Compute the physical KV cell span owned by seq_id so SWA reuse cannot overwrite it mid-D2H.
    llama_state_async::span_info span;
    const llama_kv_cache * kv_pin = nullptr;
    if (const auto * kv = dynamic_cast<const llama_kv_cache *>(memory.get())) {
        kv_pin = kv;
    } else if (const auto * kv_iswa = dynamic_cast<const llama_kv_cache_iswa *>(memory.get())) {
        kv_pin = kv_iswa->get_swa();
    } else if (const auto * hyb = dynamic_cast<const llama_memory_hybrid *>(memory.get())) {
        kv_pin = hyb->get_mem_attn();
    } else if (const auto * hyb_iswa = dynamic_cast<const llama_memory_hybrid_iswa *>(memory.get())) {
        kv_pin = hyb_iswa->get_mem_attn()->get_swa();
    }
    if (kv_pin != nullptr && seq_id >= 0) {
        const auto & cells = kv_pin->get_cells(seq_id);
        span.strm = kv_pin->get_stream(seq_id);
        uint32_t lo = cells.size();
        uint32_t hi = 0;
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
                lo = std::min(lo, i);
                hi = std::max(hi, i + 1);
            }
        }
        if (lo < hi) {
            span.cell_lo = lo;
            span.cell_hi = hi;
        }
    }
    auto now = state_queue_ordered(io.now, /*to_device =*/ false);
    state_async->submit(seq_id, io.copies, /*to_device =*/ false, !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY), std::move(after),
            std::move(now), span);
    state_seq_copies = io.copies.size();
    return io.n_bytes();
}

size_t llama_context::state_seq_set_data_async(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // the tensor data of such a state is on the device: no copy from host memory to take off this thread
        return state_seq_set_data(seq_id, src, size, flags);
    }

    llama_io_read_listed io(src, size);
    state_seq_copies = 0;
    bool ok = false;
    try {
        uint32_t magic_read;
        io.read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io.read(&seq_id_read, sizeof(seq_id_read));

        // waits for an earlier copy of the sequence, then removes its cells and places them again
        state_seq_read_data(io, seq_id, flags);
        ok = true;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
    }

    if (ok) {
        if (!state_async) {
            state_async = std::make_unique<llama_state_async>(&snapshot_pin_table);
        }
        auto now = state_queue_ordered(io.now, /*to_device =*/ true);
        state_async->submit(seq_id, io.copies, /*to_device =*/ true, /*split_rows =*/ true, {}, std::move(now));
        state_seq_copies = io.copies.size();
        return io.n_bytes();
    }

    // as state_seq_set_data after a failure (llama_io_read_i::discard): nothing read is copied. The memory left the
    // sequence empty and cleared its rows, which attention can still read, so a copy now would write them again.
    return 0;
}

size_t llama_context::state_seq_get_data_staged(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags, int32_t & row,
        const llama_state_seq_plan * plan) {
    row = -1;

    // the state copied at once, from the plan when there is one
    const auto copy_now = [&]() {
        synchronize();
        return plan ? state_seq_get_data_plan(*plan, dst, size, /*async =*/ false) : state_seq_get_data(seq_id, dst, size, flags);
    };

    try {
        check_state_loop_count();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }

    if (memory_update(false)) {
        synchronize();
    }

    // a plan of other cells fails here, as its copy would, whether or not a spare row is free
    if (plan && (plan->ctx != this || plan->epoch != state_epoch || plan->seq_id != seq_id || plan->flags != flags)) {
        LLAMA_LOG_ERROR("%s: error saving state: the plan of sequence %d is out of date\n", __func__, plan->seq_id);
        return 0;
    }

    llama_memory_recurrent * mem = nullptr;
    if (memory && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && !(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE)) {
        mem = memory->staged();
    }
    if (mem != nullptr) {
        // an earlier copy of the sequence may still write the row that is read here
        state_async_wait(seq_id);

        // a sequence the memory dropped has no state to save
        if (memory->seq_lost(seq_id)) {
            LLAMA_LOG_ERROR("%s: the memory dropped the state of sequence %d\n", __func__, seq_id);
            return 0;
        }

        const int64_t src = mem->stage_src(seq_id);
        for (uint32_t k = 0; src >= 0 && k < mem->n_stage; ++k) {
            if (!state_async_pending(llama_state_async::staged_key(k))) {
                row = k;
                break;
            }
        }
        if (row >= 0) {
            auto * hybrid_iswa = dynamic_cast<llama_memory_hybrid_iswa *>(memory.get());
            llama_kv_cache * kv_swa = hybrid_iswa ? hybrid_iswa->get_mem_attn()->get_swa() : nullptr;
            llama_kv_cache::stage_plan swa_plan;
            llama_io_write_listed io(dst, size);
            try {
                if (kv_swa != nullptr) {
                    if (!kv_swa->stage_copy(seq_id, (uint32_t) row,
                            [this](ggml_backend_dev_t dev) { return backend_from_dev(dev); }, swa_plan)) {
                        row = -1;
                        return copy_now();
                    }
                }
                std::vector<ggml_tensor *> states;
                std::vector<ggml_tensor *> stages;
                mem->stage_tensors(row, states, stages);
                rs_stage(states, stages, (int32_t) src, row);

                io.write(&io_magic, sizeof(io_magic));
                io.write(&seq_id,   sizeof(seq_id));

                if (kv_swa != nullptr) {
                    kv_swa->state_write_staged(io, seq_id, (uint32_t) row, swa_plan);
                }
                mem->state_write_staged(io, seq_id, row);
            } catch (const std::exception & err) {
                LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
                row = -1;
                return 0;
            }

            // the thread that copies reads the spare row by calls of its own, which do not wait for this thread's:
            // it waits for the copies to the spare row, queued on the backends of its devices
            std::vector<ggml_backend_event_ptr> after;
            if (!state_fence(io.copies, after)) {
                synchronize();
            }
            if (!state_async) {
                state_async = std::make_unique<llama_state_async>(&snapshot_pin_table);
            }
            auto now = state_queue_ordered(io.now, /*to_device =*/ false);
            state_async->submit(llama_state_async::staged_key(row), io.copies, /*to_device =*/ false, /*split_rows =*/ kv_swa != nullptr,
                    std::move(after), std::move(now));
            state_seq_copies = io.copies.size();
            return io.n_bytes();
        }
    }

    return copy_now();
}

ggml_backend_t llama_context::decode_stream(ggml_backend_buffer_t parent, ggml_backend_buffer_t buffer) const {
    if (parent != buffer && ggml_backend_buffer_is_meta(parent)) {
        // a rank's part of a split tensor: the meta backend's simple backend of the same rank
        const auto meta_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(parent));
        for (const auto & backend : backends) {
            if (!ggml_backend_is_meta(backend.get()) || ggml_backend_get_device(backend.get()) != meta_dev) {
                continue;
            }
            const size_t n = std::min(ggml_backend_meta_n_backends(backend.get()), ggml_backend_meta_buffer_n_bufs(parent));
            for (size_t j = 0; j < n; ++j) {
                if (ggml_backend_meta_buffer_simple_buffer(parent, j) == buffer) {
                    return ggml_backend_meta_simple_backend(backend.get(), j);
                }
            }
        }
        return nullptr;
    }
    // a whole tensor: the backend of its device, never a rank of a meta backend that happens to share it
    const auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

std::shared_ptr<llama_state_async::ordered> llama_context::state_queue_ordered(
        const std::vector<llama_state_async::copy> & copies, bool to_device) {
    return state_async->queue_ordered(copies, to_device,
            [this](ggml_backend_buffer_t parent, ggml_backend_buffer_t buffer) { return decode_stream(parent, buffer); },
            [this]() { synchronize(); });
}

uint32_t llama_context::state_staged_rows() const {
    llama_memory_recurrent * mem = memory ? memory->staged() : nullptr;
    return mem != nullptr ? mem->n_stage : 0;
}

void llama_context::state_async_set_notify(void (*notify)(void *), void * user_data) {
    if (!state_async) {
        state_async = std::make_unique<llama_state_async>(&snapshot_pin_table);
    }
    state_async->set_notify(notify, user_data);
    if (auto * kv = dynamic_cast<llama_kv_cache *>(memory.get())) {
        kv->set_state_transfers(state_async.get());
    } else if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(memory.get())) {
        iswa->get_swa()->set_state_transfers(state_async.get());
    } else if (auto * hybrid_swa = dynamic_cast<llama_memory_hybrid_iswa *>(memory.get())) {
        hybrid_swa->get_mem_attn()->get_swa()->set_state_transfers(state_async.get());
    } else if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
        hybrid->get_mem_attn()->set_state_transfers(state_async.get());
    }
}

bool llama_context::state_async_pending(llama_seq_id seq_id) const {
    return state_async && state_async->pending(seq_id);
}

void llama_context::state_async_wait(llama_seq_id seq_id) const {
    if (state_async) {
        state_async->wait(seq_id);
    }
}

void llama_context::state_async_wait(const llama_batch & batch) const {
    if (!state_async || !state_async->pending(-1)) {
        return;
    }
    if (batch.seq_id == nullptr) {
        // llama_batch_get_one: every token is of sequence 0
        state_async->wait(0);
        return;
    }
    llama_seq_id seq_id_prev = -1;
    for (int32_t i = 0; i < batch.n_tokens; i++) {
        for (int32_t s = 0; s < batch.n_seq_id[i]; s++) {
            const llama_seq_id seq_id = batch.seq_id[i][s];
            if (seq_id != seq_id_prev) {
                state_async->wait(seq_id);
                seq_id_prev = seq_id;
            }
        }
    }
}

//
// interface implementation
//

// The async saves do not wait for the work queued on the devices: the copies on the context's thread wait for it
// (llama_context::state_fence), and the rows other sequences can move are copied on the decode streams after it
// (llama_state_async::queue_ordered). A restore's placement can write rows on this thread.
size_t llama_state_seq_get_data_async(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_data_async(seq_id, dst, size, flags);
}

size_t llama_state_seq_set_data_async(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id dest_seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data_async(dest_seq_id, src, size, flags);
}

size_t llama_state_seq_get_data_staged(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags, int32_t * row) {
    int32_t taken = -1;
    const size_t res = ctx->state_seq_get_data_staged(seq_id, dst, size, flags, taken);
    if (row != nullptr) {
        *row = taken;
    } else if (taken >= 0) {
        ctx->state_async_wait(llama_state_async::staged_key(taken));
    }
    return res;
}

llama_state_seq_plan * llama_state_seq_plan_init(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_plan(seq_id, flags).release();
}

void llama_state_seq_plan_free(llama_state_seq_plan * plan) {
    delete plan;
}

size_t llama_state_seq_plan_size(const llama_state_seq_plan * plan) {
    return plan ? plan->n_bytes : 0;
}

size_t llama_state_seq_get_data_plan(llama_context * ctx, const llama_state_seq_plan * plan, uint8_t * dst, size_t size, bool async) {
    if (!async) {
        ctx->synchronize();
    }

    return ctx->state_seq_get_data_plan(*plan, dst, size, async);
}

size_t llama_state_seq_get_data_plan_staged(llama_context * ctx, const llama_state_seq_plan * plan, uint8_t * dst, size_t size, int32_t * row) {
    int32_t taken = -1;
    if (plan == nullptr) {
        if (row != nullptr) {
            *row = -1;
        }
        return 0;
    }
    const size_t res = ctx->state_seq_get_data_staged(plan->seq_id, dst, size, plan->flags, taken, plan);
    if (row != nullptr) {
        *row = taken;
    } else if (taken >= 0) {
        ctx->state_async_wait(llama_state_async::staged_key(taken));
    }
    return res;
}

uint32_t llama_state_staged_rows(const llama_context * ctx) {
    return ctx->state_staged_rows();
}

bool llama_state_staged_pending(const llama_context * ctx, int32_t row) {
    return row >= 0 && ctx->state_async_pending(llama_state_async::staged_key(row));
}

void llama_state_staged_wait(const llama_context * ctx, int32_t row) {
    if (row >= 0) {
        ctx->state_async_wait(llama_state_async::staged_key(row));
    }
}

void llama_state_seq_async_set_notify(llama_context * ctx, void (*notify)(void *), void * user_data) {
    ctx->state_async_set_notify(notify, user_data);
}

bool llama_state_seq_async_pending(const llama_context * ctx, llama_seq_id seq_id) {
    return ctx->state_async_pending(seq_id);
}

void llama_state_seq_async_wait(const llama_context * ctx, llama_seq_id seq_id) {
    ctx->state_async_wait(seq_id);
}

size_t llama_state_seq_n_copies(const llama_context * ctx) {
    return ctx->state_seq_copies;
}
