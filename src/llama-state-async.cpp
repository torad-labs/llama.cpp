#include "llama-state-async.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

static size_t llama_state_async_chunk() {
    return (size_t) ggml_env_int("LLAMA_STATE_ASYNC_CHUNK_KIB") * 1024;
}

llama_state_async::llama_state_async() : chunk(llama_state_async_chunk()), worker([this]() { run(); }) {}

llama_state_async::~llama_state_async() {
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
    }
    cv.notify_all();
    worker.join();
}

static constexpr size_t llama_state_read_scratch_bytes = 4*1024*1024;

struct llama_state_copy_plan {
    std::vector<llama_state_async::copy> & out;
    uint8_t * dst;
};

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

void llama_state_async::submit(llama_seq_id seq_id, const std::vector<copy> & copies, bool to_device, bool split_rows) {
    job next;
    next.seq_id    = seq_id;
    next.to_device = to_device;
    // copies with no list of device copies: one batched call here, which a split buffer makes as few copies per device
    std::vector<ggml_tensor *> tensors;
    std::vector<size_t>        offsets;
    std::vector<size_t>        sizes;
    std::vector<uint8_t *>     ptrs;
    for (const auto & c : copies) {
        llama_state_copy_plan p = {next.copies, c.ptr};
        const bool ok = ggml_backend_meta_tensor_ranges(c.tensor, c.offset, c.size, /*read =*/ !to_device,
            [](ggml_tensor * tensor, size_t offset, size_t size, size_t data_offset, void * userdata) {
                auto & p = *static_cast<llama_state_copy_plan *>(userdata);
                p.out.push_back({tensor, p.dst + data_offset, size, offset});
            }, &p);
        if (ok) {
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
    if (next.copies.empty()) {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(mutex);
        auto entry = n_pending.try_emplace(seq_id, 0).first;
        try {
            jobs.push_back(std::move(next));
        } catch (...) {
            if (entry->second == 0) {
                n_pending.erase(entry);
            }
            throw;
        }
        ++entry->second;
    }
    cv.notify_one();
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

static void llama_state_read_batch(const llama_state_async::copy * copies, size_t count, std::vector<uint8_t> & scratch) {
    if (count == 1) {
        ggml_backend_tensor_get(copies->tensor, copies->ptr, copies->offset, copies->size);
        return;
    }
    struct group {
        ggml_backend_buffer_type_t type;
        std::vector<const ggml_tensor *> tensors;
        std::vector<size_t> offsets, sizes, host_offsets;
        std::vector<uint8_t *> dests;
        size_t bytes = 0;
    };
    std::vector<group> groups;
    for (size_t i = 0; i < count; ++i) {
        const auto & c = copies[i];
        auto type = ggml_backend_buffer_get_type(c.tensor->view_src ? c.tensor->view_src->buffer : c.tensor->buffer);
        auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.type == type; });
        if (it == groups.end()) {
            groups.emplace_back();
            it = groups.end() - 1;
            it->type = type;
        }
        it->tensors.push_back(c.tensor);
        it->offsets.push_back(c.offset);
        it->sizes.push_back(c.size);
        it->host_offsets.push_back(it->bytes);
        it->dests.push_back(c.ptr);
        it->bytes += c.size;
    }
    for (const auto & g : groups) {
        // One contiguous destination per device lets its gather use a single D2H. Rank slices are interleaved on the CPU.
        scratch.resize(g.bytes);
        ggml_backend_tensor_get_n(g.tensors.data(), scratch.data(), g.offsets.data(), g.sizes.data(), g.host_offsets.data(), g.sizes.size());
        for (size_t j = 0; j < g.sizes.size(); ++j) {
            memcpy(g.dests[j], scratch.data() + g.host_offsets[j], g.sizes[j]);
        }
    }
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

        // Tests acknowledge the first live save and release it through a FIFO.
        if (const char * fifo = std::getenv("LLAMA_TEST_STATE_SAVE_HOLD"); fifo && cur.seq_id >= 0 && !cur.to_device) {
            static std::atomic_flag held = ATOMIC_FLAG_INIT;
            if (!held.test_and_set()) {
                std::ofstream(std::string(fifo) + ".held") << cur.seq_id << '\n';
                std::ifstream(fifo).get();
            }
        }

        if (cur.packed_split || (batched && llama_state_spans_devices(cur.copies))) {
            llama_state_dispatch_lanes(lanes, cur.copies, limit, cur.to_device);
        } else {
            // Batch consecutive copies up to the copy budget.
            std::vector<ggml_tensor *> tensors;
            std::vector<size_t> offsets, sizes, data_offsets;
            for (size_t i = 0; i < cur.copies.size();) {
                size_t n_batch = 0;
                size_t bytes = 0;
                uint8_t * base = cur.copies[i].ptr;
                while (batched && i + n_batch < cur.copies.size()) {
                    const auto & c = cur.copies[i + n_batch];
                    if (chunk > 0 && c.size > chunk - bytes) {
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
                    const size_t n = chunk > 0 ? std::min(chunk, c.size - done) : c.size - done;
                    if (cur.to_device) {
                        ggml_backend_tensor_set(c.tensor, c.ptr + done, c.offset + done, n);
                    } else {
                        ggml_backend_tensor_get(c.tensor, c.ptr + done, c.offset + done, n);
                    }
                    done += n;
                }
            }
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
        ggml_backend_tensor_set(tensor, take(size), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

    bool defers_tensors() const override { return true; }

    std::vector<llama_state_async::copy> copies;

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
        auto * dst = take(size);
        const llama_state_async::copy c = {tensor, dst, size, offset};
        if (size == 0) { return; }
        if (!llama_state_plan_split_rows(c, now)) {
            ggml_backend_tensor_get(tensor, dst, offset, size);
        }
    }

    void capture_rows() {
        // Other sequences can move these rows. Complete their reads before returning to the caller.
        std::vector<uint8_t> scratch;
        for (size_t i = 0; i < now.size();) {
            if (now[i].rows > 1 || now[i].size > llama_state_read_scratch_bytes) {
                const auto & c = now[i++];
                ggml_backend_tensor_get_2d(c.tensor, c.ptr, c.offset, c.size, c.rows, c.tensor_stride, c.data_stride);
                continue;
            }
            size_t n = 1, bytes = now[i].size;
            while (i+n < now.size() && now[i+n].rows == 1 && now[i+n].size <= llama_state_read_scratch_bytes - bytes) {
                bytes += now[i+n++].size;
            }
            llama_state_read_batch(now.data() + i, n, scratch);
            i += n;
        }
    }

    size_t n_bytes() override {
        return size_written;
    }

    bool defers_tensors() const override { return true; }

    std::vector<llama_state_async::copy> copies;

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

    std::vector<llama_state_async::copy> now;
    uint8_t * ptr;
    size_t buf_size     = 0;
    size_t size_written = 0;
};

size_t llama_context::state_seq_get_data_async(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // the tensor data of such a state stays on the device: no copy to host memory to take off this thread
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
        io.capture_rows();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }

    if (!state_async) {
        state_async = std::make_unique<llama_state_async>();
    }
    state_async->submit(seq_id, io.copies, /*to_device =*/ false, !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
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
            state_async = std::make_unique<llama_state_async>();
        }
        state_async->submit(seq_id, io.copies, /*to_device =*/ true, /*split_rows =*/ true);
        state_seq_copies = io.copies.size();
        return io.n_bytes();
    }

    // as state_seq_set_data after a failure: what was read before it is copied, on this thread
    for (const auto & c : io.copies) {
        ggml_backend_tensor_set(c.tensor, c.ptr, c.offset, c.size);
    }
    return 0;
}

size_t llama_context::state_seq_get_data_staged(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags, int32_t & row) {
    row = -1;

    try {
        check_state_loop_count();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }

    if (memory_update(false)) {
        synchronize();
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
                        return state_seq_get_data(seq_id, dst, size, flags);
                    }
                }
                std::vector<ggml_tensor *> states;
                std::vector<ggml_tensor *> stages;
                mem->stage_tensors(row, states, stages);
                rs_stage(states, stages, (int32_t) src, row);
                // the thread that copies reads the spare row by calls of its own, which do not wait for this
                // thread's: the copy to the spare row is done before it starts
                synchronize();

                io.write(&io_magic, sizeof(io_magic));
                io.write(&seq_id,   sizeof(seq_id));

                if (kv_swa != nullptr) {
                    kv_swa->state_write_staged(io, seq_id, (uint32_t) row, swa_plan);
                }
                mem->state_write_staged(io, seq_id, row);
                io.capture_rows();
            } catch (const std::exception & err) {
                LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
                row = -1;
                return 0;
            }

            if (!state_async) {
                state_async = std::make_unique<llama_state_async>();
            }
            state_async->submit(llama_state_async::staged_key(row), io.copies, /*to_device =*/ false, /*split_rows =*/ kv_swa != nullptr);
            state_seq_copies = io.copies.size();
            return io.n_bytes();
        }
    }

    return state_seq_get_data(seq_id, dst, size, flags);
}

uint32_t llama_context::state_staged_rows() const {
    llama_memory_recurrent * mem = memory ? memory->staged() : nullptr;
    return mem != nullptr ? mem->n_stage : 0;
}

void llama_context::state_async_set_notify(void (*notify)(void *), void * user_data) {
    if (!state_async) {
        state_async = std::make_unique<llama_state_async>();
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

size_t llama_state_seq_get_data_async(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data_async(seq_id, dst, size, flags);
}

size_t llama_state_seq_set_data_async(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id dest_seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data_async(dest_seq_id, src, size, flags);
}

size_t llama_state_seq_get_data_staged(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags, int32_t * row) {
    ctx->synchronize();

    int32_t taken = -1;
    const size_t res = ctx->state_seq_get_data_staged(seq_id, dst, size, flags, taken);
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
