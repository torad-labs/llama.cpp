#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-ledger.h"
#include "ggml-attn-mask.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct ggml_backend_meta_device;
struct ggml_backend_meta_buffer_type;
struct ggml_backend_meta_buffer;
struct ggml_backend_meta;

static void ggml_backend_meta_set_layout(ggml_tensor * tensor, int axis, const int64_t * counts, size_t n_devices) {
    static_assert(GGML_BACKEND_META_MAX_DEVICES * sizeof(uint32_t) <= GGML_MAX_OP_PARAMS);
    GGML_ASSERT(ggml_is_contiguous(tensor));
    GGML_ASSERT(axis >= 0 && axis < GGML_MAX_DIMS);
    for (int d = axis + 1; d < GGML_MAX_DIMS; ++d) { GGML_ASSERT(tensor->ne[d] == 1); }
    GGML_ASSERT(n_devices > 0 && n_devices <= GGML_BACKEND_META_MAX_DEVICES);
    uint32_t params[GGML_BACKEND_META_MAX_DEVICES] = {};
    int64_t total = 0;
    for (size_t i = 0; i < n_devices; ++i) {
        GGML_ASSERT(counts[i] >= 0 && counts[i] < (int64_t(1) << 30));
        GGML_ASSERT(axis != 0 || counts[i] % ggml_blck_size(tensor->type) == 0);
        params[i] = (uint32_t) counts[i];
        total += counts[i];
    }
    GGML_ASSERT(total == tensor->ne[axis]);
    // Keep all 16 counts in op_params; the first count's top two bits hold the axis.
    params[0] |= uint32_t(axis) << 30;
    memcpy(tensor->op_params, params, sizeof(params));
    tensor->flags |= GGML_TENSOR_FLAG_META;
}

void ggml_backend_meta_split_input(ggml_tensor * tensor, int axis, const int64_t * counts, size_t n_devices) {
    GGML_ASSERT(tensor->op == GGML_OP_NONE && tensor->view_src == nullptr && tensor->buffer == nullptr);
    ggml_backend_meta_set_layout(tensor, axis, counts, n_devices);
}

ggml_tensor * ggml_backend_meta_scatter(
        ggml_context * ctx, ggml_tensor * tensor, int axis, const int64_t * counts, size_t n_devices) {
    ggml_tensor * result = ggml_reshape_4d(ctx, tensor, tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);
    ggml_backend_meta_set_layout(result, axis, counts, n_devices);
    return result;
}

ggml_tensor * ggml_backend_meta_gather(ggml_context * ctx, ggml_tensor * tensor) {
    ggml_tensor * result = ggml_pad(ctx, tensor, 0, 0, 0, 0);
    result->flags |= GGML_TENSOR_FLAG_META;
    return result;
}

ggml_tensor * ggml_backend_meta_reduce(ggml_context * ctx, ggml_tensor * tensor) {
    ggml_tensor * result = ggml_cont(ctx, tensor);
    result->flags |= GGML_TENSOR_FLAG_META;
    return result;
}

static bool meta_expert_banks(const ggml_tensor * t) {
    return (t->flags & GGML_TENSOR_FLAG_META_EXPERT_BANKS) != 0;
}

static bool meta_expert_bonus(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW && meta_expert_banks(t) && t->view_offs != 0;
}

static int meta_expert_width_axis(const ggml_tensor * weight) {
    return weight->type == GGML_TYPE_Q3_K ? 1 : 0;
}

ggml_tensor * ggml_backend_meta_expert_bank(ggml_context * ctx, ggml_tensor * weight, bool bonus) {
    GGML_ASSERT(meta_expert_banks(weight) && weight->op == GGML_OP_NONE);
    int64_t ne[] = {weight->ne[0], weight->ne[1], weight->ne[2]};
    ne[meta_expert_width_axis(weight)] = ne[meta_expert_width_axis(weight)]/9*(bonus ? 1 : 8);
    const size_t nb1 = ggml_row_size(weight->type, ne[0]);
    const size_t bytes = nb1*ne[1]*ne[2];
    auto * view = ggml_view_3d(ctx, weight, ne[0], ne[1], ne[2], nb1, nb1*ne[1], bonus ? ggml_nbytes(weight) - bytes : 0);
    view->flags |= GGML_TENSOR_FLAG_META_EXPERT_BANKS;
    ggml_format_name(view, "%s.%s", weight->name, bonus ? "bonus" : "base");
    return view;
}

void ggml_backend_meta_local_mat_id(ggml_tensor * mat) {
    GGML_ASSERT(mat->op == GGML_OP_MUL_MAT_ID && meta_expert_banks(mat->src[0]) && !meta_expert_bonus(mat->src[0]));
    mat->flags |= GGML_TENSOR_FLAG_META;
}

void ggml_backend_meta_set_stream_view(ggml_tensor * view, const int64_t * counts, const int64_t * first, size_t n_devices) {
    GGML_ASSERT(view->op == GGML_OP_VIEW && view->src[0] == view->view_src && view->view_offs == 0);
    GGML_ASSERT(ggml_is_contiguous(view->src[0]) && view->src[0]->ne[3] == 1);
    GGML_ASSERT(view->nb[3] == view->src[0]->nb[2]);
    GGML_ASSERT(n_devices > 0 && n_devices <= GGML_BACKEND_META_MAX_DEVICES);
    uint32_t params[GGML_BACKEND_META_MAX_DEVICES] = {};
    int64_t total = 0;
    for (size_t j = 0; j < n_devices; ++j) {
        GGML_ASSERT(counts[j] >= 0 && counts[j] <= UINT16_MAX && first[j] >= 0 && first[j] <= UINT16_MAX);
        params[j] = uint32_t(counts[j]) | (uint32_t(first[j]) << 16);
        total += counts[j];
    }
    GGML_ASSERT(total == view->ne[3]);
    memcpy(view->op_params, params, sizeof(params));
    view->flags |= GGML_TENSOR_FLAG_META;
}

ggml_tensor * ggml_backend_meta_get_rows_local(ggml_context * ctx, ggml_tensor * cache, ggml_tensor * indices) {
    GGML_ASSERT(ggml_n_dims(cache) <= 2 && ggml_n_dims(indices) == 1);
    ggml_tensor * result = ggml_get_rows(ctx, cache, indices);
    result->flags |= GGML_TENSOR_FLAG_META;
    return result;
}

ggml_tensor * ggml_backend_meta_set_rows_local(ggml_context * ctx, ggml_tensor * cache, ggml_tensor * rows, ggml_tensor * indices) {
    GGML_ASSERT(ggml_n_dims(cache) <= 2 && ggml_n_dims(rows) <= 2 && ggml_n_dims(indices) == 1);
    ggml_tensor * result = ggml_set_rows(ctx, cache, rows, indices);
    result->flags |= GGML_TENSOR_FLAG_META;
    return result;
}

const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
            return "0";
        case GGML_BACKEND_SPLIT_AXIS_1:
            return "1";
        case GGML_BACKEND_SPLIT_AXIS_2:
            return "2";
        case GGML_BACKEND_SPLIT_AXIS_3:
            return "3";
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_LOCAL:
            return "LOCAL";
        case GGML_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case GGML_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            GGML_ABORT("fatal error");
    }
}

//
// meta backend device
//

struct ggml_backend_meta_device_context {
    std::vector<ggml_backend_dev_t>     simple_devs;
    std::vector<ggml_backend_supports_op_storage_t> storage_support;
    ggml_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;

    std::string name;
    std::string description;

    ggml_backend_meta_device_context(
            std::vector<ggml_backend_dev_t> simple_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) :
            simple_devs(std::move(simple_devs)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud) {
        name        = std::string("Meta(");
        description = std::string("Meta(");
        for (size_t i = 0; i < this->simple_devs.size(); i++) {
            const auto dev = this->simple_devs[i];
            const auto reg = ggml_backend_dev_backend_reg(dev);
            storage_support.push_back(reg ? reinterpret_cast<ggml_backend_supports_op_storage_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_supports_op_storage")) : nullptr);
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += ggml_backend_dev_name       (dev);
            description += ggml_backend_dev_description(dev);
        }
        name        += ")";
        description += ")";
    }

    bool operator<(const ggml_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud);
    }
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev);

static const char * ggml_backend_meta_device_get_name(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * ggml_backend_meta_device_get_description(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void ggml_backend_meta_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (ggml_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

static enum ggml_backend_dev_type ggml_backend_meta_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_META;

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = ggml_backend_meta_device_get_name(dev);
    props->description = ggml_backend_meta_device_get_description(dev);
    props->type        = ggml_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    ggml_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.
        /* .events                = */ true,
        /* .mmap_support          = */ true,
    };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_dev_props tmp_props;
        ggml_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                = props->caps.async                && tmp_props.caps.async;
        props->caps.host_buffer          = props->caps.host_buffer          && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr = props->caps.buffer_from_host_ptr && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events               = props->caps.events               && tmp_props.caps.events;
        props->caps.mmap_support         = props->caps.mmap_support         && tmp_props.caps.mmap_support;
    }
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev);

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op);

static bool ggml_backend_meta_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    ggml_backend_dev_t dev_buft = ggml_backend_buft_get_device(buft);
    if (!ggml_backend_dev_is_meta(dev_buft)) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx      = (const ggml_backend_meta_device_context *) dev->context;
    const ggml_backend_meta_device_context * meta_buft_dev_ctx = (const ggml_backend_meta_device_context *) dev_buft->context;
    if (meta_dev_ctx->simple_devs.size() != meta_buft_dev_ctx->simple_devs.size()) {
        return false;
    }
    for (size_t i = 0; i < meta_dev_ctx->simple_devs.size(); i++) {
        if (meta_dev_ctx->simple_devs[i] != meta_buft_dev_ctx->simple_devs[i]) {
            return false;
        }
    }
    return true;
}

static ggml_backend_event_t ggml_backend_meta_device_event_new(ggml_backend_dev_t dev);

static void ggml_backend_meta_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event);

static void ggml_backend_meta_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event);

static const ggml_backend_device_i ggml_backend_meta_device_iface = {
    /* .get_name             = */ ggml_backend_meta_device_get_name,
    /* .get_description      = */ ggml_backend_meta_device_get_description,
    /* .get_memory           = */ ggml_backend_meta_device_get_memory,
    /* .get_type             = */ ggml_backend_meta_device_get_type,
    /* .get_props            = */ ggml_backend_meta_device_get_props,
    /* .init_backend         = */ ggml_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_meta_device_supports_op,
    /* .supports_buft        = */ ggml_backend_meta_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ ggml_backend_meta_device_event_new,
    /* .event_free           = */ ggml_backend_meta_device_event_free,
    /* .event_synchronize    = */ ggml_backend_meta_device_event_synchronize,
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_meta_device_iface.get_name;
}

static size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t meta_dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->simple_devs.size();
}

static ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t meta_dev, size_t index) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    GGML_ASSERT(index < meta_dev_ctx->simple_devs.size());
    return meta_dev_ctx->simple_devs[index];
}

static int64_t ggml_backend_meta_steady_now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

static uint64_t ggml_backend_meta_rank_all_mask(size_t n_ranks) {
    if (n_ranks == 0) {
        return 0;
    }
    return n_ranks >= 64 ? ~uint64_t(0) : ((uint64_t(1) << n_ranks) - 1);
}

// A meta event is an event of each simple device, recorded on its simple backend after the work the meta backend queued
// there: it has completed once each participating rank has completed without failure.
struct ggml_backend_meta_event_context {
    std::vector<ggml_backend_event_t> simple_events;
    mutable std::mutex                fold_mtx;
    ggml_backend_meta_event_fold      fold = {};
};

static bool ggml_backend_meta_event_is_meta(ggml_backend_event_t event) {
    return event != nullptr && ggml_backend_dev_is_meta(event->device) && event->context != nullptr;
}

static ggml_backend_event_t ggml_backend_meta_device_event_new(ggml_backend_dev_t dev) {
    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    ggml_backend_meta_event_context * event_ctx = new ggml_backend_meta_event_context;
    event_ctx->simple_events.reserve(n_devs);
    for (size_t j = 0; j < n_devs; j++) {
        ggml_backend_event_t simple_event = ggml_backend_event_new(ggml_backend_meta_dev_simple_dev(dev, j));
        if (simple_event == nullptr) {
            for (ggml_backend_event_t e : event_ctx->simple_events) {
                ggml_backend_event_free(e);
            }
            delete event_ctx;
            return nullptr;
        }
        event_ctx->simple_events.push_back(simple_event);
    }
    event_ctx->fold = {};
    event_ctx->fold.n_ranks = (uint32_t) n_devs;
    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event_ctx,
    };
}

static void ggml_backend_meta_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    ggml_backend_meta_event_context * event_ctx = (ggml_backend_meta_event_context *) event->context;
    for (ggml_backend_event_t simple_event : event_ctx->simple_events) {
        ggml_backend_event_free(simple_event);
    }
    delete event_ctx;
    delete event;
}

static void ggml_backend_meta_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    ggml_backend_meta_event_context * event_ctx = (ggml_backend_meta_event_context *) event->context;
    const size_t n_ranks = event_ctx->simple_events.size();
    int64_t done_ns[GGML_BACKEND_META_MAX_DEVICES] = {};
    for (size_t j = 0; j < n_ranks; j++) {
        ggml_backend_event_synchronize(event_ctx->simple_events[j]);
        done_ns[j] = ggml_backend_meta_steady_now_ns();
    }
    std::lock_guard<std::mutex> lock(event_ctx->fold_mtx);
    for (size_t j = 0; j < n_ranks; j++) {
        event_ctx->fold.completed_mask |= (uint64_t(1) << j);
        event_ctx->fold.complete_ns[j] = done_ns[j];
    }
    if (event_ctx->fold.sealed && event_ctx->fold.failed_mask == 0 &&
            event_ctx->fold.expected_mask != 0 &&
            (event_ctx->fold.completed_mask & event_ctx->fold.expected_mask) == event_ctx->fold.expected_mask) {
        event_ctx->fold.completed = true;
    }
}

size_t ggml_backend_meta_event_n_ranks(ggml_backend_event_t event) {
    if (!ggml_backend_meta_event_is_meta(event)) {
        return 0;
    }
    const auto * event_ctx = (const ggml_backend_meta_event_context *) event->context;
    return event_ctx->simple_events.size();
}

ggml_backend_event_t ggml_backend_meta_event_simple(ggml_backend_event_t event, size_t index) {
    if (!ggml_backend_meta_event_is_meta(event)) {
        return nullptr;
    }
    const auto * event_ctx = (const ggml_backend_meta_event_context *) event->context;
    if (index >= event_ctx->simple_events.size()) {
        return nullptr;
    }
    return event_ctx->simple_events[index];
}

bool ggml_backend_meta_event_arm(ggml_backend_event_t event, uint64_t step_generation, uint64_t expected_mask) {
    if (!ggml_backend_meta_event_is_meta(event)) {
        return false;
    }
    auto * event_ctx = (ggml_backend_meta_event_context *) event->context;
    const size_t n_ranks = event_ctx->simple_events.size();
    const uint64_t all_mask = ggml_backend_meta_rank_all_mask(n_ranks);
    const uint64_t mask = expected_mask == 0 ? all_mask : expected_mask;
    if (mask == 0 || (mask & ~all_mask) != 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(event_ctx->fold_mtx);
    event_ctx->fold = {};
    event_ctx->fold.step_generation = step_generation;
    event_ctx->fold.expected_mask   = mask;
    event_ctx->fold.n_ranks         = (uint32_t) n_ranks;
    event_ctx->fold.sealed          = true;
    return true;
}

bool ggml_backend_meta_event_record_ranks(ggml_backend_t meta_backend, ggml_backend_event_t event, uint64_t rank_mask) {
    if (!ggml_backend_is_meta(meta_backend) || !ggml_backend_meta_event_is_meta(event)) {
        return false;
    }
    const size_t n_backends = ggml_backend_meta_n_backends(meta_backend);
    auto * event_ctx = (ggml_backend_meta_event_context *) event->context;
    if (event_ctx->simple_events.size() != n_backends) {
        return false;
    }
    const uint64_t all_mask = ggml_backend_meta_rank_all_mask(n_backends);
    uint64_t mask = rank_mask;
    {
        std::lock_guard<std::mutex> lock(event_ctx->fold_mtx);
        if (mask == 0) {
            mask = (event_ctx->fold.sealed && event_ctx->fold.expected_mask != 0) ? event_ctx->fold.expected_mask : all_mask;
        }
        if (mask == 0 || (mask & ~all_mask) != 0) {
            return false;
        }
        if (!event_ctx->fold.sealed) {
            event_ctx->fold = {};
            event_ctx->fold.expected_mask = mask;
            event_ctx->fold.n_ranks       = (uint32_t) n_backends;
            event_ctx->fold.sealed        = true;
        }
    }
    int64_t beg_ns[GGML_BACKEND_META_MAX_DEVICES] = {};
    int64_t end_ns[GGML_BACKEND_META_MAX_DEVICES] = {};
    for (size_t j = 0; j < n_backends; j++) {
        if ((mask & (uint64_t(1) << j)) == 0) {
            continue;
        }
        beg_ns[j] = ggml_backend_meta_steady_now_ns();
        ggml_backend_event_record(event_ctx->simple_events[j], ggml_backend_meta_simple_backend(meta_backend, j));
        end_ns[j] = ggml_backend_meta_steady_now_ns();
    }
    std::lock_guard<std::mutex> lock(event_ctx->fold_mtx);
    for (size_t j = 0; j < n_backends; j++) {
        if ((mask & (uint64_t(1) << j)) == 0) {
            continue;
        }
        event_ctx->fold.recorded_mask |= (uint64_t(1) << j);
        event_ctx->fold.enqueue_begin_ns[j] = beg_ns[j];
        event_ctx->fold.enqueue_end_ns[j]   = end_ns[j];
    }
    return true;
}

bool ggml_backend_meta_event_complete_rank(ggml_backend_event_t event, size_t rank, bool ok, int64_t complete_ns) {
    if (!ggml_backend_meta_event_is_meta(event)) {
        return false;
    }
    auto * event_ctx = (ggml_backend_meta_event_context *) event->context;
    const size_t n_ranks = event_ctx->simple_events.size();
    if (rank >= n_ranks) {
        return false;
    }
    const uint64_t bit = uint64_t(1) << rank;
    const int64_t ts = complete_ns != 0 ? complete_ns : ggml_backend_meta_steady_now_ns();
    std::lock_guard<std::mutex> lock(event_ctx->fold_mtx);
    if (event_ctx->fold.sealed && (event_ctx->fold.expected_mask & bit) == 0) {
        return false;
    }
    if (!ok) {
        event_ctx->fold.failed_mask |= bit;
        event_ctx->fold.completed = false;
        event_ctx->fold.complete_ns[rank] = ts;
        return false;
    }
    if (event_ctx->fold.failed_mask != 0) {
        return false;
    }
    if ((event_ctx->fold.completed_mask & bit) != 0) {
        return false;
    }
    event_ctx->fold.completed_mask |= bit;
    event_ctx->fold.complete_ns[rank] = ts;
    if (event_ctx->fold.sealed && event_ctx->fold.expected_mask != 0 &&
            event_ctx->fold.completed_mask == event_ctx->fold.expected_mask &&
            !event_ctx->fold.completed) {
        event_ctx->fold.completed = true;
        return true;
    }
    return false;
}

bool ggml_backend_meta_event_synchronize_fold(ggml_backend_event_t event, ggml_backend_meta_event_fold * out_fold) {
    if (!ggml_backend_meta_event_is_meta(event)) {
        return false;
    }
    auto * event_ctx = (ggml_backend_meta_event_context *) event->context;
    const size_t n_ranks = event_ctx->simple_events.size();
    const uint64_t all_mask = ggml_backend_meta_rank_all_mask(n_ranks);
    uint64_t mask = all_mask;
    {
        std::lock_guard<std::mutex> lock(event_ctx->fold_mtx);
        if (event_ctx->fold.sealed) {
            mask = event_ctx->fold.expected_mask;
            const uint64_t missing = mask & ~event_ctx->fold.recorded_mask;
            if (missing != 0) {
                event_ctx->fold.failed_mask |= missing;
                event_ctx->fold.completed = false;
                if (out_fold != nullptr) {
                    *out_fold = event_ctx->fold;
                }
                return false;
            }
        }
    }
    int64_t done_ns[GGML_BACKEND_META_MAX_DEVICES] = {};
    for (size_t j = 0; j < n_ranks; j++) {
        if ((mask & (uint64_t(1) << j)) == 0) {
            continue;
        }
        ggml_backend_event_synchronize(event_ctx->simple_events[j]);
        done_ns[j] = ggml_backend_meta_steady_now_ns();
    }
    std::lock_guard<std::mutex> lock(event_ctx->fold_mtx);
    event_ctx->fold.sealed        = true;
    event_ctx->fold.expected_mask = mask;
    for (size_t j = 0; j < n_ranks; j++) {
        if ((mask & (uint64_t(1) << j)) == 0) {
            continue;
        }
        event_ctx->fold.completed_mask |= (uint64_t(1) << j);
        event_ctx->fold.complete_ns[j] = done_ns[j];
    }
    event_ctx->fold.completed = (event_ctx->fold.failed_mask == 0 &&
            event_ctx->fold.expected_mask != 0 &&
            (event_ctx->fold.completed_mask & event_ctx->fold.expected_mask) == event_ctx->fold.expected_mask);
    if (out_fold != nullptr) {
        *out_fold = event_ctx->fold;
    }
    return event_ctx->fold.completed;
}

bool ggml_backend_meta_event_get_fold(ggml_backend_event_t event, ggml_backend_meta_event_fold * out_fold) {
    if (!ggml_backend_meta_event_is_meta(event) || out_fold == nullptr) {
        return false;
    }
    const auto * event_ctx = (const ggml_backend_meta_event_context *) event->context;
    std::lock_guard<std::mutex> lock(event_ctx->fold_mtx);
    *out_fold = event_ctx->fold;
    return true;
}

ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    GGML_ASSERT(n_devs <= GGML_BACKEND_META_MAX_DEVICES);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<ggml_backend_meta_device_context>>         ctxs;
    static std::map<ggml_backend_meta_device_context, struct ggml_backend_device> meta_devs;

    std::vector<ggml_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    ggml_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<ggml_backend_meta_device_context>(ctx));

    struct ggml_backend_device meta_dev = {
        /*iface  =*/ ggml_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

//
// meta backend buffer type
//

struct ggml_backend_meta_buffer_type_context {
    std::vector<ggml_backend_buffer_type_t> simple_bufts;

    std::string name;

    ggml_backend_meta_buffer_type_context(std::vector<ggml_backend_buffer_type_t> simple_bufts) : simple_bufts(std::move(simple_bufts)) {
        name = "Meta(";
        for (size_t i = 0; i < this->simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_buft_name(this->simple_bufts[i]);
        }
        name += ")";
    }

    bool operator<(const ggml_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

static size_t ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_type_t meta_buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * ggml_backend_meta_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

static ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    GGML_ASSERT(index < meta_buft_ctx->simple_bufts.size());
    return meta_buft_ctx->simple_bufts[index];
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors);

static size_t ggml_backend_meta_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        GGML_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t ggml_backend_meta_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, ggml_backend_buft_get_max_size(ggml_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

static const ggml_backend_meta_split_state & ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync);

// The graph allocator sizes every node through this buffer type before any of them is placed in a
// meta buffer, so their split states are still unresolved then and the sizing saw only whole
// tensors: each rank's slot carried the slices of the others along the split axis. A 128-query
// case on four ranks reserved about 2.28x what the same case reserves unsplit, per rank
// (docs/torad/research/inkling-2-small/13-batched-serving-results.md). During a reserve pass the
// states resolve through the very same op rules the runtime walk uses, over a provisional
// zero-sized buffer that carries the caches: its context never serves compute, so nothing reads
// those entries but later passes, where the cached headers decide staleness just as at runtime.
//
// GGML_META_MERGED_RESERVE_LEGACY=1 keeps the merged-width sizing.

// defined once ggml_backend_meta_buffer_context is
static void ggml_backend_meta_measure_cache_bound(ggml_backend_buffer_t prov);
static void ggml_backend_meta_measure_cache_clear(ggml_backend_buffer_t prov);
static bool ggml_backend_meta_measure_sync_epoch(ggml_backend_buffer_t prov, uint64_t epoch);
static bool ggml_backend_meta_measure_is_cached(const ggml_tensor * tensor);
static bool ggml_backend_meta_measure_is_foreign(ggml_backend_buffer_t prov, const ggml_tensor * tensor);
static void ggml_backend_meta_measure_add_foreign(ggml_backend_buffer_t prov, const ggml_tensor * tensor);

// One provisional buffer per buffer type, shared by the reserve passes: measuring happens under a
// mutex, and a pass holds it while it walks. The buffers hold nothing of the graphs; only their
// contexts keep the measure-time split caches. They live as long as they are needed and more than
// one process exit order would predict is fine at this size.
static ggml_backend_buffer_t ggml_backend_meta_measure_buffer(ggml_backend_buffer_type_t buft) {
    static std::map<ggml_backend_buffer_type_t, ggml_backend_buffer_ptr> * const buffers = new std::map<
        ggml_backend_buffer_type_t, ggml_backend_buffer_ptr>();
    const auto it = buffers->find(buft);
    if (it != buffers->end()) { return it->second.get(); }
    // A small non-zero size keeps every backend's zero-size allocation paths out of the picture.
    ggml_backend_buffer_ptr prov(ggml_backend_buft_alloc_buffer(buft, 4096));
    GGML_ASSERT(prov);
    ggml_backend_buffer_set_usage(prov.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    return buffers->emplace(buft, std::move(prov)).first->second.get();
}

namespace {

// Attaches the provisional buffer to a tensor and, before the walk descends there, to every
// unbuffered tensor its states depend on: sources, views included. Everything attached goes back in
// reverse order when the measure ends, so placement never sees a node carrying a buffer ahead of
// time. The traversal keeps going through tensors that already hold real meta buffers - their
// subtrees may hide plain-buffered leaves deeper down - and any reachable tensor whose storage
// lives elsewhere sets foreign: such tensors resolve through paths of their own at runtime, not
// through this one, so the caller sizes the node whole. The seen-set walks cycles safely.
class ggml_meta_measure_attach {
    ggml_backend_buffer_t                                        prov;
public:
    struct scratch {
        std::vector<ggml_tensor *> stack;
        std::vector<ggml_tensor *> attached;
        std::unordered_set<const ggml_tensor *> seen_buffered;
    };

private:
    scratch & work;

public:
    bool foreign = false;

    ggml_meta_measure_attach(const ggml_tensor * root, ggml_backend_buffer_t prov_, bool use_cache, scratch & work_)
            : prov(prov_), work(work_) {
        work.stack.push_back(const_cast<ggml_tensor *>(root));
        while (!work.stack.empty()) {
            ggml_tensor * t = work.stack.back();
            work.stack.pop_back();
            if (!t || t->buffer == prov) { continue; }
            if (use_cache && ggml_backend_meta_measure_is_foreign(prov, t)) {
                foreign = true;
                continue;
            }
            if (t->buffer && !ggml_backend_buffer_is_meta(t->buffer)) {
                // only meta-backed tensors resolve here at all: leave every other buffer's holder
                // out entirely, and let the merged-width sizing answer for the node
                foreign = true;
                continue;
            }
            if (!t->buffer) {
                work.attached.push_back(t);
                t->buffer = prov;
            }
            if (use_cache && t != root && ggml_backend_meta_measure_is_cached(t)) {
                continue;
            }
            if (t->buffer != prov && !work.seen_buffered.insert(t).second) {
                continue;
            }
            // every slot, not up to the first gap: flash attention keeps sources past empty ones
            // (Inkling 2 reads a reshaped tensor in a late slot), and the runtime walk checks them
            // all, so the traversal here must visit exactly what that walk can reach
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (t->src[i]) { work.stack.push_back(t->src[i]); }
            }
            if (t->view_src) {
                work.stack.push_back(t->view_src);
            }
        }
    }

    ~ggml_meta_measure_attach() {
        for (auto * tensor : work.attached) {
            tensor->buffer = nullptr;
        }
        work.attached.clear();
        work.seen_buffered.clear();
    }
};

} // namespace

// The split state of an unbuffered tensor, resolved the way the runtime resolves it once tensors
// are placed. Each measurement starts from an empty cache: a context rebuilds its graphs into the
// memory a reset freed, so the same addresses come back with other bytes and other buffers between
// reserves, and no state may be carried across a reallocation. The walk under it stays short enough
// that nothing is lost by resolving afresh every time.
static bool ggml_backend_meta_measure_op_splits(
        ggml_backend_buffer_type_t buft, const ggml_tensor * tensor,
        ggml_backend_meta_split_state & state,
        ggml_backend_meta_split_state src_states[GGML_MAX_SRC]) {
    static std::mutex measure_mutex;
    std::lock_guard<std::mutex> lock(measure_mutex);

    ggml_backend_buffer_t prov = ggml_backend_meta_measure_buffer(buft);
    const bool use_cache = ggml_backend_meta_measure_sync_epoch(prov, ggml_gallocr_measure_epoch());
    static ggml_meta_measure_attach::scratch work;
    ggml_meta_measure_attach attach(tensor, prov, use_cache, work);
    if (attach.foreign) {
        if (use_cache) {
            ggml_backend_meta_measure_add_foreign(prov, tensor);
        }
        // some reachable source keeps its storage elsewhere: nothing here may resolve through the
        // meta machinery, and the node sizes as the whole tensor instead
        state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {}, {1}, 1};
        return false;
    }
    const auto & split = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ true);
    state.axis = split.axis;
    if (state.axis >= 0 && state.axis < GGML_MAX_DIMS) {
        state = split;
    }
    if (src_states && state.axis >= 0 && state.axis < GGML_MAX_DIMS) {
        for (int m = 0; m < GGML_MAX_SRC; ++m) {
            if (tensor->src[m]) {
                src_states[m] = ggml_backend_meta_get_split_state(tensor->src[m], /*assume_sync =*/ true);
            } else {
                src_states[m] = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {}, {1}, 1};
            }
        }
    }

    // A long serving life rebuilds many graphs over one process: bound the measure cache like any
    // cache that no reset knows about. Headers keep later passes honest after this.
    ggml_backend_meta_measure_cache_bound(prov);
    return true;
}

// Whether sizing this op from its slice geometry stays correct at every simple backend today:
// ops whose backends add scratch that reads source shapes keep their merged-width reserve, and so
// does a pad, which gathers whatever it pads over.
static bool ggml_backend_meta_alloc_size_may_shard(const ggml_tensor * tensor) {
    switch (tensor->op) {
        case GGML_OP_FLASH_ATTN_EXT_SPARSE:
        case GGML_OP_GATED_DELTA_NET:     // the chunked prefill scratch reads the ubatch rows
        case GGML_OP_PAD:                 // a pad over a split gathers: each device writes the whole extent
        case GGML_OP_TOP_K_CANDIDATES:    // candidates write padding beside their slices
            return false;
        default:
            return true;
    }
}

static ggml_tensor ggml_backend_meta_shard_tensor_desc(const ggml_tensor * src, int split_dim, int64_t ne_shard) {
    ggml_tensor out = *src;
    out.buffer   = nullptr;
    out.view_src = nullptr;
    out.data     = nullptr;
    if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
        out.ne[split_dim] = ne_shard;
        for (int k = 0; k < GGML_MAX_DIMS; ++k) {
            out.nb[k] = src->nb[k];
            if (src->nb[k] > src->nb[split_dim] ||
                    (src->nb[k] == src->nb[split_dim] && k > split_dim)) {
                out.nb[k] = src->nb[k] * ne_shard / src->ne[split_dim];
            }
        }
    }
    return out;
}

static size_t ggml_backend_meta_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    static const bool legacy = ggml_env_switch("GGML_META_MERGED_RESERVE_LEGACY");
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    // A tensor placed outside this pass (a weight, an input with storage, or one mid-placement)
    // sizes as it always did; so does anything whose slice geometry would not be smaller.
    if (!legacy && !tensor->buffer && !tensor->view_src && tensor->data == nullptr &&
            ggml_backend_meta_alloc_size_may_shard(tensor)) {
        ggml_backend_meta_split_state state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {}, {1}, 1};
        ggml_backend_meta_split_state src_states[GGML_MAX_SRC];
        const bool is_fa_ext = tensor->op == GGML_OP_FLASH_ATTN_EXT;
        if (ggml_backend_meta_measure_op_splits(buft, tensor, state, is_fa_ext ? src_states : nullptr) &&
                state.axis >= 0 && state.axis < GGML_MAX_DIMS) {
            const int split_dim = state.axis;
            GGML_ASSERT(state.n_segments <= 16);
            const ggml_backend_dev_t meta_dev = ggml_backend_buft_get_device(buft);
            const auto * dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;

            if (is_fa_ext) {
                const ggml_tensor * Q = tensor->src[0];
                const ggml_tensor * K = tensor->src[1];
                const ggml_tensor * V = tensor->src[2];
                // Head-split FLASH_ATTN_EXT: Q/K/V split on axis 2 (dst axis 1) with preserved GQA ratio per rank.
                bool fa_can_shard = n_simple_bufts > 0 && Q && K && V &&
                        state.axis == GGML_BACKEND_SPLIT_AXIS_1 && state.n_segments == 1 && state.nr[0] == 1 &&
                        src_states[0].axis == GGML_BACKEND_SPLIT_AXIS_2 && src_states[0].n_segments == 1 && src_states[0].nr[0] == 1 &&
                        src_states[1].axis == GGML_BACKEND_SPLIT_AXIS_2 && src_states[1].n_segments == 1 && src_states[1].nr[0] == 1 &&
                        src_states[2].axis == GGML_BACKEND_SPLIT_AXIS_2 && src_states[2].n_segments == 1 && src_states[2].nr[0] == 1 &&
                        Q->ne[2] > 0 && K->ne[2] > 0 && V->ne[2] == K->ne[2] && Q->ne[2] % K->ne[2] == 0;
                const auto fold_root = [](const ggml_tensor * t, size_t & offs) -> const ggml_tensor * {
                    offs = t ? t->view_offs : 0;
                    const ggml_tensor * r = t ? t->view_src : nullptr;
                    while (r && r->view_src) {
                        offs += r->view_offs;
                        r = r->view_src;
                    }
                    return r;
                };
                size_t k_offs = 0, v_offs = 0, hot_offs = 0;
                const ggml_tensor * k_root = fold_root(K, k_offs);
                const ggml_tensor * v_root = fold_root(V, v_offs);
                const ggml_tensor * hot_src = ggml_flash_attn_ext_get_hot_kv(tensor);
                const ggml_tensor * hot_root = fold_root(hot_src, hot_offs);
                const ggml_tensor * k_holder = k_root ? k_root : K;
                if (fa_can_shard && k_holder && k_holder->buffer) {
                    const ggml_backend_buffer_type_t mapped = ggml_backend_dev_mapped_buffer_type(meta_dev);
                    if (mapped && k_holder->buffer->buft == mapped) {
                        fa_can_shard = false;
                    }
                }
                if (fa_can_shard && (k_offs % (size_t) K->ne[2] != 0 || v_offs % (size_t) V->ne[2] != 0 ||
                        (hot_src && (hot_src->ne[2] <= 0 || hot_offs % (size_t) hot_src->ne[2] != 0)))) {
                    fa_can_shard = false;
                }
                if (fa_can_shard && tensor->src[6] &&
                        !(src_states[6].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_states[6].n_segments == 1 && src_states[6].nr[0] == 1)) {
                    fa_can_shard = false;
                }
                if (fa_can_shard && tensor->src[9] &&
                        !(src_states[9].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_states[9].n_segments == 1 && src_states[9].nr[0] == 1)) {
                    fa_can_shard = false;
                }
                if (fa_can_shard && hot_src &&
                        !(src_states[5].axis == GGML_BACKEND_SPLIT_AXIS_2 && src_states[5].n_segments == 1 && src_states[5].nr[0] == 1)) {
                    fa_can_shard = false;
                }
                if (fa_can_shard) {
                    const int64_t gqa_full = Q->ne[2] / K->ne[2];
                    for (size_t i = 0; i < n_simple_bufts; ++i) {
                        const int64_t q_ne = src_states[0].ne[i];
                        const int64_t k_ne = src_states[1].ne[i];
                        if (q_ne <= 0 || k_ne <= 0 || state.ne[i] != q_ne || src_states[2].ne[i] != k_ne ||
                                q_ne % k_ne != 0 || q_ne / k_ne != gqa_full ||
                                (tensor->src[6] && src_states[6].ne[i] != q_ne) ||
                                (tensor->src[9] && src_states[9].ne[i] != q_ne) ||
                                (hot_src && src_states[5].ne[i] != k_ne)) {
                            fa_can_shard = false;
                            break;
                        }
                    }
                }
                if (fa_can_shard) {
                    size_t max_alloc_size = 0;
                    bool all_supported = true;
                    for (size_t i = 0; i < n_simple_bufts && all_supported; ++i) {
                        const int64_t q_ne = src_states[0].ne[i];
                        const int64_t k_ne = src_states[1].ne[i];
                        ggml_tensor shard   = ggml_backend_meta_shard_tensor_desc(tensor, split_dim, state.ne[i]);
                        ggml_tensor q_shard = ggml_backend_meta_shard_tensor_desc(Q, 2, q_ne);
                        ggml_tensor k_shard = ggml_backend_meta_shard_tensor_desc(K, 2, k_ne);
                        ggml_tensor v_shard = ggml_backend_meta_shard_tensor_desc(V, 2, k_ne);
                        ggml_tensor k_root_dummy = {};
                        ggml_tensor v_root_dummy = {};
                        ggml_tensor hot_root_dummy = {};
                        if (k_root) {
                            k_shard.view_src  = &k_root_dummy;
                            k_shard.view_offs = (k_offs / (size_t) K->ne[2]) * (size_t) k_ne;
                        }
                        if (V == K) {
                            shard.src[2] = &k_shard;
                        } else {
                            if (v_root) {
                                v_shard.view_src  = (v_root == K) ? &k_shard : ((v_root == k_root) ? &k_root_dummy : &v_root_dummy);
                                v_shard.view_offs = (v_offs / (size_t) V->ne[2]) * (size_t) k_ne;
                            }
                            shard.src[2] = &v_shard;
                        }
                        shard.src[0] = &q_shard;
                        shard.src[1] = &k_shard;

                        ggml_tensor mask_shard = {};
                        if (tensor->src[3] && src_states[3].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                                src_states[3].n_segments == 1 && src_states[3].nr[0] == 1) {
                            mask_shard   = ggml_backend_meta_shard_tensor_desc(tensor->src[3], 2, src_states[3].ne[i]);
                            shard.src[3] = &mask_shard;
                        }
                        ggml_tensor sinks4_shard = {};
                        if (tensor->src[4] && !tensor->src[9] && src_states[4].axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                                src_states[4].n_segments == 1 && src_states[4].nr[0] == 1) {
                            sinks4_shard = ggml_backend_meta_shard_tensor_desc(tensor->src[4], 0, src_states[4].ne[i]);
                            shard.src[4] = &sinks4_shard;
                        }
                        ggml_tensor hot_shard = {};
                        if (hot_src) {
                            hot_shard = ggml_backend_meta_shard_tensor_desc(hot_src, 2, k_ne);
                            if (hot_root) {
                                hot_shard.view_src  = &hot_root_dummy;
                                hot_shard.view_offs = (hot_offs / (size_t) hot_src->ne[2]) * (size_t) k_ne;
                            }
                            shard.src[5] = &hot_shard;
                        }
                        ggml_tensor table_shard = {};
                        if (tensor->src[6]) {
                            table_shard  = ggml_backend_meta_shard_tensor_desc(tensor->src[6], 1, q_ne);
                            shard.src[6] = &table_shard;
                        }
                        ggml_tensor sinks9_shard = {};
                        if (tensor->src[9]) {
                            sinks9_shard = ggml_backend_meta_shard_tensor_desc(tensor->src[9], 0, q_ne);
                            shard.src[9] = &sinks9_shard;
                        }

                        if (!ggml_backend_dev_supports_op(dev_ctx->simple_devs[i], &shard)) {
                            all_supported = false;
                            break;
                        }
                        const size_t alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), &shard);
                        max_alloc_size = std::max(max_alloc_size, alloc_size);
                    }
                    if (all_supported) {
                        return max_alloc_size;
                    }
                }
            } else {
                // admission is whole-node: every rank's device must support the sharded op it will run,
                // exactly what placement asserts later for the tensors it builds
                size_t max_alloc_size = 0;
                bool all_supported = true;
                for (size_t i = 0; i < n_simple_bufts && all_supported; i++) {
                    // The slice of rank i along the split axis, with the strides its placement will
                    // carry: a dim ordered outside the split one scales by the same ratio
                    // ggml_backend_meta_buffer_make_simple_tensors applies.
                    int64_t ne_shard = 0;
                    for (size_t s = 0; s < state.n_segments; ++s) {
                        ne_shard += state.ne[s*n_simple_bufts + i] * state.nr[s];
                    }
                    ggml_tensor shard = ggml_backend_meta_shard_tensor_desc(tensor, split_dim, ne_shard);
                    if (!ggml_backend_dev_supports_op(dev_ctx->simple_devs[i], &shard)) {
                        all_supported = false;
                        break;
                    }
                    const size_t alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), &shard);
                    max_alloc_size = std::max(max_alloc_size, alloc_size);
                }
                if (all_supported) {
                    return max_alloc_size;
                }
            }
        }
    }

    size_t max_alloc_size = 0;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), tensor);
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

static bool ggml_backend_meta_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    // Meta addresses are virtual even when every underlying buffer is on the host.
    GGML_UNUSED(buft);
    return false;
}

static const struct ggml_backend_buffer_type_i ggml_backend_meta_buffer_type_iface = {
    /* .get_name            = */ ggml_backend_meta_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_meta_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_meta_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_meta_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_meta_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_meta_buffer_type_is_host,
};

bool ggml_backend_buft_is_meta(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_meta_buffer_type_iface.get_name;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev) {
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            return &it->second;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_bufts.push_back(ggml_backend_dev_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i)));
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);

    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

ggml_backend_buffer_type_t ggml_backend_dev_mapped_buffer_type(ggml_backend_dev_t dev) {
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return ggml_backend_dev_buffer_type(dev);
    }
    if (!ggml_backend_dev_is_meta(dev)) {
        using factory = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
        auto fn = (factory) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_mapped_buffer_type");
        return fn ? fn(dev) : nullptr;
    }
    static std::mutex mutex;
    static std::map<ggml_backend_dev_t, ggml_backend_buffer_type> buffers;
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto found = buffers.find(dev);
        if (found != buffers.end()) { return &found->second; }
    }
    std::vector<ggml_backend_buffer_type_t> simple;
    for (size_t i = 0; i < ggml_backend_meta_dev_n_devs(dev); ++i) {
        auto buft = ggml_backend_dev_mapped_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i));
        if (!buft) { return nullptr; }
        simple.push_back(buft);
    }
    std::lock_guard<std::mutex> lock(mutex);
    auto found = buffers.find(dev);
    if (found != buffers.end()) { return &found->second; }
    return &buffers.emplace(dev, ggml_backend_buffer_type{ggml_backend_meta_buffer_type_iface, dev,
        new ggml_backend_meta_buffer_type_context(std::move(simple))}).first->second;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_buffer_type_t simple_host_buft = ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

//
// meta backend buffer
//

// Container to hold the tensor slices per simple ggml backend buffer.
struct ggml_backend_meta_simple_tensor_container {
    std::vector<ggml_context_ptr> ctxs;
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> simple_tensors;

    ggml_backend_meta_simple_tensor_container(const ggml_init_params & params, const int n_simple) {
        ctxs.reserve(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs.emplace_back(ggml_init(params));
        }
    }
    ggml_backend_meta_simple_tensor_container() {}
};

// The simple tensors of one meta tensor, in a context of their own so that they can be freed without the others.
struct ggml_backend_meta_simple_tensor_entry {
    ggml_context_ptr           ctx;
    std::vector<ggml_tensor *> simple_tensors;
};

struct ggml_backend_meta_buffer_context {
    // The tensors allocated with the buffer (ggml_backend_meta_alloc_ctx_tensors_from_buft) have their simple tensors
    // here for as long as the buffer lives.
    ggml_backend_meta_simple_tensor_container stc_static;
    // Every tensor initialized in the buffer later has its own entry: the tensors of a graph in a compute buffer, and
    // the views of stc_static's tensors that graphs and state copies make, which use the buffer of their source. The
    // meta backend does not see such a tensor freed, and what holds one may compute with it long after it was made (a
    // graph computed again without being allocated again, a graph slot, another context's graph over the same weights,
    // a state copy's views), so its simple tensors are kept until its address is initialized again in this buffer (the
    // tensor that had it is gone) or the buffer is freed. The contexts that graphs are made in are reused, so the
    // addresses repeat and the entries stay as many as the tensors of the graphs.
    std::unordered_map<const ggml_tensor *, ggml_backend_meta_simple_tensor_entry> initialized;
    std::vector<ggml_backend_buffer_ptr> bufs;
    // the simple buffers are another meta buffer's, which frees them (ggml_backend_meta_buffer_alias)
    bool alias = false;

    static constexpr size_t nbtc = offsetof(ggml_tensor, extra) + sizeof(ggml_tensor::extra);
    struct cached_split {
        ggml_backend_meta_split_state first;
        char second[nbtc];
        bool owned_rows = false;
    };

    // Pointer-stable chunked cache with flat open-addressed lookup and O(1) epoch clear.
    struct split_cache {
        static constexpr size_t chunk_bits = 6;
        static constexpr size_t chunk_size = size_t(1) << chunk_bits;

        struct slot {
            const ggml_tensor * key = nullptr;
            uint32_t            epoch = 0;
            uint32_t            idx[2] = { UINT32_MAX, UINT32_MAX };
        };

        std::vector<slot>                            dir;
        std::vector<std::unique_ptr<cached_split[]>> chunks;
        uint32_t                                     cur_epoch = 1;
        uint32_t                                     used      = 0;
        size_t                                       n_keys    = 0;

        static size_t hash_ptr(const ggml_tensor * p) {
            uint64_t x = (uint64_t) (uintptr_t) p;
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdULL;
            x ^= x >> 33;
            return (size_t) x;
        }

        cached_split & at(uint32_t pos) {
            return chunks[pos >> chunk_bits][pos & (chunk_size - 1)];
        }

        const cached_split & at(uint32_t pos) const {
            return chunks[pos >> chunk_bits][pos & (chunk_size - 1)];
        }

        void rehash(size_t new_cap) {
            std::vector<slot> next(new_cap);
            const size_t mask = new_cap - 1;
            for (const slot & s : dir) {
                if (s.epoch != cur_epoch) {
                    continue;
                }
                size_t pos = hash_ptr(s.key) & mask;
                while (next[pos].epoch == cur_epoch) {
                    pos = (pos + 1) & mask;
                }
                next[pos] = s;
            }
            dir.swap(next);
        }

        const cached_split * find(const ggml_tensor * key, bool assume_sync) const {
            if (n_keys == 0) {
                return nullptr;
            }
            const size_t mask = dir.size() - 1;
            size_t pos = hash_ptr(key) & mask;
            while (true) {
                const slot & s = dir[pos];
                if (s.epoch != cur_epoch) {
                    return nullptr;
                }
                if (s.key == key) {
                    const uint32_t idx = s.idx[assume_sync];
                    return idx == UINT32_MAX ? nullptr : &at(idx);
                }
                pos = (pos + 1) & mask;
            }
        }

        cached_split & get_or_insert(const ggml_tensor * key, bool assume_sync) {
            if ((n_keys + 1) * 10 > dir.size() * 7) {
                rehash(dir.empty() ? 64 : dir.size() * 2);
            }
            const size_t mask = dir.size() - 1;
            size_t pos = hash_ptr(key) & mask;
            while (true) {
                slot & s = dir[pos];
                if (s.epoch != cur_epoch || s.key == key) {
                    const bool is_new_key = s.epoch != cur_epoch;
                    uint32_t idx = is_new_key ? UINT32_MAX : s.idx[assume_sync];
                    if (idx == UINT32_MAX) {
                        const uint32_t next_idx = used;
                        if ((next_idx >> chunk_bits) >= chunks.size()) {
                            chunks.emplace_back(new cached_split[chunk_size]);
                        }
                        used = next_idx + 1;
                        idx  = next_idx;
                    }
                    if (is_new_key) {
                        s.key    = key;
                        s.epoch  = cur_epoch;
                        s.idx[0] = UINT32_MAX;
                        s.idx[1] = UINT32_MAX;
                        n_keys++;
                    }
                    s.idx[assume_sync] = idx;
                    return at(idx);
                }
                pos = (pos + 1) & mask;
            }
        }

        void erase(const ggml_tensor * key, bool assume_sync) {
            if (n_keys == 0) {
                return;
            }
            const size_t mask = dir.size() - 1;
            size_t pos = hash_ptr(key) & mask;
            while (dir[pos].epoch == cur_epoch) {
                if (dir[pos].key == key) {
                    dir[pos].idx[assume_sync] = UINT32_MAX;
                    return;
                }
                pos = (pos + 1) & mask;
            }
        }

        size_t size() const { return used; }

        void clear() {
            if (n_keys == 0 && used == 0) {
                return;
            }
            n_keys = 0;
            used   = 0;
            if (++cur_epoch == 0) {
                cur_epoch = 1;
                std::fill(dir.begin(), dir.end(), slot{});
            }
        }

        void reset_storage() {
            clear();
            chunks.clear();
            chunks.shrink_to_fit();
            dir.clear();
            dir.shrink_to_fit();
        }
    };

    struct ptr_set {
        struct slot {
            const ggml_tensor * key   = nullptr;
            uint32_t            epoch = 0;
        };

        std::vector<slot> dir;
        uint32_t          cur_epoch = 1;
        size_t            n_keys    = 0;

        void rehash(size_t new_cap) {
            std::vector<slot> next(new_cap);
            const size_t mask = new_cap - 1;
            for (const slot & s : dir) {
                if (s.epoch != cur_epoch) {
                    continue;
                }
                size_t pos = split_cache::hash_ptr(s.key) & mask;
                while (next[pos].epoch == cur_epoch) {
                    pos = (pos + 1) & mask;
                }
                next[pos] = s;
            }
            dir.swap(next);
        }

        bool count(const ggml_tensor * key) const {
            if (n_keys == 0) {
                return false;
            }
            const size_t mask = dir.size() - 1;
            size_t pos = split_cache::hash_ptr(key) & mask;
            while (dir[pos].epoch == cur_epoch) {
                if (dir[pos].key == key) {
                    return true;
                }
                pos = (pos + 1) & mask;
            }
            return false;
        }

        void insert(const ggml_tensor * key) {
            if ((n_keys + 1) * 10 > dir.size() * 7) {
                rehash(dir.empty() ? 256 : dir.size() * 2);
            }
            const size_t mask = dir.size() - 1;
            size_t pos = split_cache::hash_ptr(key) & mask;
            while (dir[pos].epoch == cur_epoch) {
                if (dir[pos].key == key) {
                    return;
                }
                pos = (pos + 1) & mask;
            }
            dir[pos] = { key, cur_epoch };
            n_keys++;
        }

        size_t size() const { return n_keys; }

        void clear() {
            if (n_keys == 0) {
                return;
            }
            n_keys = 0;
            if (++cur_epoch == 0) {
                cur_epoch = 1;
                std::fill(dir.begin(), dir.end(), slot{});
            }
        }
    };

    split_cache split_state_cache;
    // Only leaves allocated with this buffer. Graph views can borrow the buffer, not these entries.
    std::unordered_map<const ggml_tensor *, cached_split> permanent_splits;
    uint64_t measure_epoch = 0;
    ptr_set measure_foreign;

    int debug;

    ggml_backend_meta_buffer_context(
            ggml_backend_meta_simple_tensor_container & stc_static, const std::vector<ggml_backend_buffer_t> & bufs)
            : stc_static(std::move(stc_static)) {
        this->bufs.reserve(bufs.size());
        for (ggml_backend_buffer_t buf : bufs) {
            this->bufs.emplace_back(buf);
        }
        const char * GGML_META_DEBUG = getenv("GGML_META_DEBUG");
        debug = GGML_META_DEBUG ? atoi(GGML_META_DEBUG) : 0;
    }

    // nullptr for a tensor that was not initialized in this buffer
    const std::vector<ggml_tensor *> * find_simple_tensors(const ggml_tensor * tensor) const {
        if (!stc_static.simple_tensors.empty()) {
            const auto it_static = stc_static.simple_tensors.find(tensor);
            if (it_static != stc_static.simple_tensors.end()) {
                return &it_static->second;
            }
        }
        const auto it = initialized.find(tensor);
        return it != initialized.end() ? &it->second.simple_tensors : nullptr;
    }
};

// Bounds the measure-time split-state cache of a provisional buffer: a long serving life rebuilds
// many graphs over one process, and no reset knows about this cache. Headers keep later passes
// honest after it clears.
static const ggml_backend_meta_buffer_context::cached_split * ggml_backend_meta_find_split(const ggml_tensor * tensor, bool assume_sync);

static void ggml_backend_meta_measure_cache_clear(ggml_backend_buffer_t prov) {
    auto * ctx = (ggml_backend_meta_buffer_context *) prov->context;
    if (!ctx->alias) {
        ctx->split_state_cache.clear();
        ctx->measure_foreign.clear();
    }
}

static void ggml_backend_meta_measure_cache_bound(ggml_backend_buffer_t prov) {
    auto * ctx = (ggml_backend_meta_buffer_context *) prov->context;
    if (!ctx->alias && (ctx->split_state_cache.size() > 65536 || ctx->measure_foreign.size() > 65536)) {
        ctx->split_state_cache.clear();
        ctx->measure_foreign.clear();
    }
}

static bool ggml_backend_meta_measure_sync_epoch(ggml_backend_buffer_t prov, uint64_t epoch) {
    auto * ctx = (ggml_backend_meta_buffer_context *) prov->context;
    if (epoch == 0 || ctx->measure_epoch != epoch) {
        ggml_backend_meta_measure_cache_clear(prov);
        ctx->measure_epoch = epoch;
    }
    return epoch != 0;
}

static bool ggml_backend_meta_measure_is_cached(const ggml_tensor * tensor) {
    return ggml_backend_meta_find_split(tensor, true) != nullptr;
}

static bool ggml_backend_meta_measure_is_foreign(ggml_backend_buffer_t prov, const ggml_tensor * tensor) {
    const auto * ctx = (const ggml_backend_meta_buffer_context *) prov->context;
    return ctx->measure_foreign.count(tensor) != 0;
}

static void ggml_backend_meta_measure_add_foreign(ggml_backend_buffer_t prov, const ggml_tensor * tensor) {
    auto * ctx = (ggml_backend_meta_buffer_context *) prov->context;
    if (!ctx->alias) {
        ctx->measure_foreign.insert(tensor);
    }
}

static void ggml_backend_meta_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    if (buf_ctx->alias) {
        for (ggml_backend_buffer_ptr & simple : buf_ctx->bufs) {
            (void) simple.release();
        }
    }
    delete buf_ctx;
}

size_t ggml_backend_meta_buffer_n_bufs(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

ggml_backend_buffer_t ggml_backend_meta_buffer_simple_buffer(ggml_backend_buffer_t meta_buf, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());
    return buf_ctx->bufs[index].get();
}

static struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());

    const std::vector<ggml_tensor *> * simple_tensors = buf_ctx->find_simple_tensors(tensor);
    return simple_tensors != nullptr ? (*simple_tensors)[index] : nullptr;
}

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const auto * ctx = (const ggml_backend_meta_device_context *) dev->context;
    ggml_tensor local_op;
    if ((op->flags & GGML_TENSOR_FLAG_META) && (op->op == GGML_OP_GET_ROWS || op->op == GGML_OP_SET_ROWS)) {
        local_op = *op;
        local_op.flags &= ~GGML_TENSOR_FLAG_META;
        op = &local_op;
    }
    for (size_t rank = 0; rank < ctx->simple_devs.size(); ++rank) {
        // Shape checks use one consistent logical graph. Storage checks use the allocated rank tensors separately.
        if (!ggml_backend_dev_supports_op(ctx->simple_devs[rank], op)) { return false; }
        if (!ctx->storage_support[rank]) { continue; }
        const auto simple = [&](const ggml_tensor * tensor, bool & unresolved) -> const ggml_tensor * {
            if (!tensor) { return nullptr; }
            if (tensor->buffer && tensor->data && ggml_backend_buffer_is_meta(tensor->buffer)) {
                const auto * storage = (const ggml_backend_meta_buffer_context *) tensor->buffer->context;
                const auto * parts = storage->find_simple_tensors(tensor);
                if (parts && rank < parts->size()) { return (*parts)[rank]; }
            }
            const ggml_tensor * root = tensor;
            while (root->view_src) { root = root->view_src; }
            if (root->buffer && root->data && ggml_backend_buffer_is_meta(root->buffer)) {
                const auto * storage = (const ggml_backend_meta_buffer_context *) root->buffer->context;
                const auto * parts = storage->find_simple_tensors(root);
                if (parts && rank < parts->size()) {
                    unresolved = tensor != root;
                    return (*parts)[rank];
                }
            }
            return tensor;
        };
        bool unresolved[GGML_MAX_SRC + 1] = {};
        const ggml_tensor * tensors[GGML_MAX_SRC + 1] = {};
        tensors[0] = simple(op, unresolved[0]);
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            tensors[i+1] = simple(op->src[i], unresolved[i+1]);
        }
        if (!ctx->storage_support[rank](op, tensors, unresolved)) { return false; }
    }
    return true;
}

struct ggml_backend_meta_view_layout {
    ggml_backend_meta_split_state split = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    size_t offsets[GGML_BACKEND_META_MAX_DEVICES] = {};
};

static const ggml_tensor * ggml_backend_meta_view_base(const ggml_tensor * tensor) {
    // ggml flattens view_src, but a scatter changes ownership without changing that root.
    // Keep the logical source when its byte intervals can be sliced directly.
    return tensor->src[0] && ggml_is_contiguous(tensor->src[0]) ? tensor->src[0] : tensor->view_src;
}

static bool ggml_backend_meta_has_stream_view(const ggml_tensor * tensor) {
    while (tensor && tensor->view_src) {
        if (tensor->op == GGML_OP_VIEW && (tensor->flags & GGML_TENSOR_FLAG_META)) { return true; }
        tensor = tensor->src[0];
    }
    return false;
}

// bytes spanned by all dims except skip_dim
static size_t ggml_backend_meta_inner_extent(const struct ggml_tensor * tensor, int skip_dim) {
    size_t extent = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (i != skip_dim && tensor->ne[i] > 1) {
            extent += (size_t) (tensor->ne[i] - 1) * tensor->nb[i];
        }
    }
    return extent;
}

// the view dim that holds the split axis of src, or -1
// all other dims of src and view must stay inside one slab of that axis
static int ggml_backend_meta_view_slab_dim(const struct ggml_tensor * view, const struct ggml_tensor * src, int axis) {
    const size_t slab = src->nb[axis];
    if (ggml_backend_meta_inner_extent(src, axis) >= slab) {
        return -1;
    }
    for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
        if (view->ne[dim] == src->ne[axis] && view->nb[dim] == slab) {
            return ggml_backend_meta_inner_extent(view, dim) < slab ? dim : -1;
        }
    }
    return -1;
}

static const ggml_backend_meta_split_state & ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync);

static const ggml_backend_meta_buffer_context::cached_split * ggml_backend_meta_find_split(const ggml_tensor * tensor, bool assume_sync) {
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        // named before the abort: whoever handed a foreign tensor here sees which one and why
        GGML_LOG_ERROR("%s: tensor '%s' op=%s type=%s sits in buffer '%s', not a meta one\n", __func__,
                ggml_get_name(tensor), ggml_op_name(tensor->op), ggml_type_name(tensor->type),
                tensor->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(tensor->buffer)) : "(none)");
    }
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    auto * ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    if (!ctx->permanent_splits.empty()) {
        if (const auto it = ctx->permanent_splits.find(tensor); it != ctx->permanent_splits.end()) {
            return &it->second;
        }
    }
    const auto * cached = ctx->split_state_cache.find(tensor, assume_sync);
    if (cached == nullptr) { return nullptr; }
    if (ctx->measure_epoch == 0 && memcmp(cached->second, tensor, sizeof(cached->second)) != 0) {
        ctx->split_state_cache.clear();
        return nullptr;
    }
    return cached;
}

static const ggml_backend_meta_buffer_context::cached_split & ggml_backend_meta_cached_split(const ggml_tensor * tensor, bool assume_sync) {
    const auto * split = ggml_backend_meta_find_split(tensor, assume_sync);
    GGML_ASSERT(split);
    return *split;
}

static bool ggml_backend_meta_cached_owns_rows(const ggml_tensor * tensor) {
    return tensor && ggml_backend_buffer_is_meta(tensor->buffer) && ggml_backend_meta_cached_split(tensor, true).owned_rows;
}

// Whether a tensor holds rows the devices own (-sm dp): its split was declared with ggml_backend_meta_split_input, a
// scatter or a stream view, or it was computed from a tensor that was. Each device then holds a contiguous run of the
// tensor's bytes along the split axis. A tensor split by the device's callback (-sm tensor) holds no such run: the
// output of a fused projection, concatenated from head-split parts, holds every device's q, then every device's k, and
// a view of it can't be cut by byte intervals.
static bool ggml_backend_meta_owns_rows(const ggml_tensor * tensor) {
    if (!tensor || !ggml_backend_buffer_is_meta(tensor->buffer)) { return false; }
    ggml_backend_meta_get_split_state(tensor, true);
    return ggml_backend_meta_cached_split(tensor, true).owned_rows;
}

static bool ggml_backend_meta_slice_view(const ggml_tensor * tensor, const ggml_backend_meta_split_state & source,
        size_t n_devices, bool owns_rows, ggml_backend_meta_view_layout & layout) {
    const ggml_tensor * root = ggml_backend_meta_view_base(tensor);
    // A named weight can be a storage view of one segment without being a graph operation.
    const bool packed_matrix = tensor->op == GGML_OP_NONE && root && root == tensor->view_src &&
        root->op == GGML_OP_NONE && source.n_segments > 1 && source.axis == GGML_BACKEND_SPLIT_AXIS_1 &&
        ggml_is_matrix(root) && ggml_is_matrix(tensor) && root->ne[0] == tensor->ne[0];
    // A weight the callback splits in one segment also holds a contiguous run a device along the split axis (the rows of
    // a head that a model reads fewer of than it stores, as Inkling 2's padded vocabulary)
    const bool weight_run = root != nullptr && root->view_src == nullptr && root->buffer != nullptr &&
        ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        source.n_segments == 1 && source.nr[0] == 1;
    if ((tensor->op != GGML_OP_VIEW && !packed_matrix) || root == nullptr || !ggml_is_contiguous(root) ||
            source.axis < 0 || source.axis >= GGML_MAX_DIMS || !(owns_rows || weight_run || packed_matrix)) {
        return false;
    }
    for (int d = source.axis + 1; d < GGML_MAX_DIMS; ++d) { if (root->ne[d] != 1) { return false; } }
    if (source.axis == 0 && ggml_blck_size(root->type) != 1) { return false; }
    const size_t stride = root->nb[source.axis];
    GGML_ASSERT(tensor->view_offs >= root->view_offs);
    const size_t begin = tensor->view_offs - root->view_offs;
    if (source.n_segments != 1 || source.nr[0] != 1) {
        if (!ggml_is_contiguous(tensor)) { return false; }
        const size_t end = begin + ggml_nbytes(tensor);
        size_t segment_begin = 0;
        size_t local_begin[GGML_BACKEND_META_MAX_DEVICES] = {};
        for (size_t s = 0; s < source.n_segments; ++s) {
            size_t group_bytes = 0;
            for (size_t j = 0; j < n_devices; ++j) { group_bytes += source.ne[s*n_devices + j]*stride; }
            const size_t segment_end = segment_begin + source.nr[s]*group_bytes;
            if (group_bytes && begin >= segment_begin && end <= segment_end &&
                    (begin - segment_begin) % group_bytes == 0 && (end - begin) % group_bytes == 0) {
                int axis = packed_matrix ? 1 : ggml_n_dims(tensor) - 1;
                while (!packed_matrix && axis > 0 && tensor->nb[axis] >= group_bytes) { --axis; }
                if (tensor->nb[axis]*tensor->ne[axis] != group_bytes) { return false; }
                layout.split.axis = ggml_backend_meta_split_axis(axis);
                for (size_t j = 0; j < n_devices; ++j) {
                    const size_t bytes = source.ne[s*n_devices + j]*stride;
                    if (bytes % tensor->nb[axis] != 0) { return false; }
                    layout.split.ne[j] = bytes/tensor->nb[axis];
                    layout.offsets[j] = local_begin[j] + (begin - segment_begin)/group_bytes*bytes;
                }
                return true;
            }
            for (size_t j = 0; j < n_devices; ++j) { local_begin[j] += source.nr[s]*source.ne[s*n_devices + j]*stride; }
            segment_begin = segment_end;
        }
        return false;
    }
    size_t owner_begin = 0;
    if (ggml_is_contiguous(tensor)) {
        const int axis = ggml_n_dims(tensor) - 1;
        const size_t unit_bytes = tensor->nb[axis];
        const int64_t unit_elements = axis == 0 ? ggml_blck_size(tensor->type) : 1;
        const size_t end = begin + ggml_nbytes(tensor);
        layout.split.axis = ggml_backend_meta_split_axis(axis);
        for (size_t j = 0; j < n_devices; ++j) {
            const size_t owner_end = owner_begin + source.ne[j]*stride;
            const size_t lo = std::max(begin, owner_begin);
            const size_t hi = std::min(end, owner_end);
            if (hi > lo) {
                if ((hi - lo) % unit_bytes != 0) { return false; }
                layout.split.ne[j] = (hi - lo)/unit_bytes * unit_elements;
                layout.offsets[j] = lo - owner_begin;
            }
            owner_begin = owner_end;
        }
        return true;
    }
    // A cache view can shorten the cell axis while keeping the full stride between streams.
    const int axis = ggml_n_dims(tensor) - 1;
    if (tensor->nb[axis] != stride) { return false; }
    ggml_tensor plane = *tensor;
    plane.ne[axis] = 1;
    const size_t inner_offset = begin % stride;
    if (ggml_nbytes(&plane) > stride - inner_offset) { return false; }
    const size_t first = begin / stride;
    const size_t end = first + tensor->ne[axis];
    layout.split.axis = ggml_backend_meta_split_axis(axis);
    for (size_t j = 0; j < n_devices; ++j) {
        const size_t owner_end = owner_begin + source.ne[j];
        const size_t lo = std::max(first, owner_begin);
        const size_t hi = std::min(end, owner_end);
        if (hi > lo) {
            layout.split.ne[j] = hi - lo;
            layout.offsets[j] = (lo - owner_begin)*stride + inner_offset;
        }
        owner_begin = owner_end;
    }
    return true;
}

struct ggml_backend_meta_src_splits {
    const ggml_backend_meta_split_state * states[GGML_MAX_SRC];

    const ggml_backend_meta_split_state & operator[](size_t i) const { return *states[i]; }
};

static const ggml_backend_meta_split_state & ggml_backend_meta_calculate_split_state(const struct ggml_tensor * tensor, bool assume_sync) {
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for llama.cpp this currently does not manifest as a bug there.
    // However, in a broader ggml context with arbitrary ggml graphs this can lead to unexpected results.
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;

    const auto owned_rows = ggml_backend_meta_cached_owns_rows;

    auto split_states_equal = [&](const ggml_backend_meta_split_state & a, const ggml_backend_meta_split_state & b) -> bool {
        if (a.axis != b.axis) {
            return false;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const ggml_backend_meta_src_splits & src_ss, bool scalar_only) -> ggml_backend_meta_split_state {
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                ret = src_ss[i];
            } else if (!split_states_equal(src_ss[i], ret)) {
                ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                break;
            }
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            // no sources (ARANGE): every device computes the same values
            ret = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
            for (int i = 0; i < GGML_MAX_SRC && tensor->src[i]; ++i) {
                const auto * src = tensor->src[i];
                GGML_LOG_ERROR("%s src%d=[%lld,%lld,%lld,%lld] split=%d\n", tensor->name, i,
                    (long long) src->ne[0], (long long) src->ne[1], (long long) src->ne[2], (long long) src->ne[3], (int) src_ss[i].axis);
            }
            GGML_ABORT("unsupported %s split: node=%s src0=%s axis=%d src1=%s axis=%d", ggml_op_name(tensor->op),
                tensor->name, tensor->src[0] ? tensor->src[0]->name : "-", (int) src_ss[0].axis,
                tensor->src[1] ? tensor->src[1]->name : "-", (int) src_ss[1].axis);
        }
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        if ((src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_LOCAL && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) ||
            (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_LOCAL && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED)) {
            GGML_ASSERT(tensor->op == GGML_OP_MUL);
            return {GGML_BACKEND_SPLIT_AXIS_LOCAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // GGML_OP_ADD_ID
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        const ggml_backend_meta_split_axis concat_axis = ggml_backend_meta_split_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        // Both split along the axis they are concatenated on, in the same ratio (checked below): each device
        // concatenates its own slices, so the result holds the devices' [src0 src1] one after the other, as a fused
        // projection's output holds its parts. glm5next concatenates its KDA q, k and v for one short conv so.
        if (src_ss[0].axis == concat_axis && src_ss[1].axis == concat_axis) {
            return {concat_axis, {0}, {1}, 1};
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        if (tensor->op == GGML_OP_MUL_MAT_ID && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2) {
            GGML_ASSERT(src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1);
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_LOCAL);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_LOCAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            ggml_backend_meta_split_state ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
            ret.nr[0] = 1;
            ret.n_segments = 1;
            return ret;
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (tensor->op == GGML_OP_MUL_MAT && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[1].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->src[0]->ne[src_ss[1].axis] == 1);
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            if (tensor->op == GGML_OP_MUL_MAT_ID && (tensor->flags & GGML_TENSOR_FLAG_META)) {
                return {GGML_BACKEND_SPLIT_AXIS_LOCAL, {0}, {1}, 1};
            }
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return src_ss[0];
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_reshape = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == ggml_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {ggml_backend_meta_split_axis(ggml_n_dims(tensor) - 1), {0}, {1}, 1};
                    }
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {ggml_backend_meta_split_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1};
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr[0]      == 1);
                        return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                    }
                }
                GGML_ABORT("shape mismatch for %s: node=%s [%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] src=%s [%" PRId64 ",%" PRId64
                    ",%" PRId64 ",%" PRId64 "] split on axis %d in %u segments", ggml_op_name(tensor->op), tensor->name,
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3], tensor->src[0]->name, tensor->src[0]->ne[0],
                    tensor->src[0]->ne[1], tensor->src[0]->ne[2], tensor->src[0]->ne[3], (int) src_ss[0].axis, src_ss[0].n_segments);
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_LOCAL:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_cpy = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        if (ggml_backend_meta_has_stream_view(tensor->src[0])) {
            const int axis = src_ss[0].axis;
            GGML_ASSERT(axis >= 0 && axis < GGML_MAX_DIMS);
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                if (tensor->nb[d] == tensor->src[0]->nb[axis] && tensor->ne[d] == tensor->src[0]->ne[axis]) {
                    auto ret = src_ss[0];
                    ret.axis = ggml_backend_meta_split_axis(d);
                    return ret;
                }
            }
        }
        if (ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        const int axis = src_ss[0].axis;
        {
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                return src_ss[0];
            }
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
            GGML_ABORT("fatal error");
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL ||
                src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_LOCAL) {
            return src_ss[0];
        }
        // a view that only regroups dims inside one slab of the split axis keeps the split,
        // the per-device strides are only rescaled above nb[axis] (e.g. the KV streams of a permuted q)
        if (axis >= 0 && axis < GGML_MAX_DIMS && tensor->view_offs == tensor->src[0]->view_offs) {
            const int dim = ggml_backend_meta_view_slab_dim(tensor, tensor->src[0], axis);
            if (dim >= 0) {
                ggml_backend_meta_split_state ret = src_ss[0];
                ret.axis = ggml_backend_meta_split_axis(dim);
                return ret;
            }
        }
        // permuted view: split the view dim that spans the src split axis, other dims must be inside one element of it or outside the span
        if (ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            const size_t nb_axis = tensor->src[0]->nb[axis];
            const size_t nb_next = tensor->src[0]->nb[axis+1];
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 || tensor->nb[dim] < nb_axis || tensor->nb[dim]*tensor->ne[dim] != nb_next) {
                    continue;
                }
                bool others_ok = true;
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (i == dim || tensor->ne[i] == 1) {
                        continue;
                    }
                    others_ok = others_ok && (tensor->nb[i]*tensor->ne[i] <= tensor->nb[dim] || tensor->nb[i] % nb_next == 0);
                }
                if (others_ok) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
        }
        GGML_ABORT("view of permuted tensor not implemented");
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_permute = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_LOCAL:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_transpose = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_LOCAL:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_get_rows = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1) {
            GGML_ASSERT(tensor->src[0]->ne[2] == tensor->src[1]->ne[1]);
            return src_ss[0];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                tensor->src[0]->ne[2] == 1 && tensor->src[0]->ne[3] == 1) {
            ggml_backend_meta_split_state ret = src_ss[1];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_1;
            return ret;
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == src_ss[0].axis - 1 && src_ss[2].axis == src_ss[0].axis) {
            return src_ss[2];
        }
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(split_states_equal(src_ss[0], src_ss[2]));
        return src_ss[0];
    };

    auto handle_rope = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->src[0]->ne[2] == tensor->src[1]->ne[0]);
            return src_ss[0];
        }
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    auto handle_pad = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                ((tensor->flags & GGML_TENSOR_FLAG_META) ||
                 tensor->op_params[2*src_ss[0].axis + 0] != 0 || tensor->op_params[2*src_ss[0].axis + 1] != 0)) {
            // along the split axis: a gather, every device ends up with the whole (ggml_backend_meta_is_gather)
            GGML_ASSERT(src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1);
            GGML_ASSERT(tensor->op_params[2*GGML_MAX_DIMS] == 0); // not circular
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        return src_ss[0];
    };

    auto handle_batch_axes = [&](const ggml_backend_meta_src_splits & src_ss, int output_axis,
            std::initializer_list<int> axes) -> ggml_backend_meta_split_state {
        size_t i = 0;
        for (int axis : axes) {
            if (tensor->src[i]) {
                const bool compatible = axis < 0 ? src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED :
                    (src_ss[i].axis == axis || (tensor->src[i]->ne[axis] == 1 && src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED));
                if (!compatible) {
                    GGML_ABORT("unsupported batch split: node=%s op=%s src%zu=%s axis=%d expected=%d",
                        tensor->name, ggml_op_name(tensor->op), i, tensor->src[i]->name, (int) src_ss[i].axis, axis);
                }
            }
            ++i;
        }
        return {ggml_backend_meta_split_axis(output_axis), {0}, {1}, 1};
    };

    auto handle_flash_attn_ext = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(!tensor->src[10] || src_ss[10].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_3) {
            return handle_batch_axes(src_ss, 3, {3, 3, 3, 3, -1, 3, 3, 1, 1, 3});
        }
        const bool has_hot_kv = tensor->src[6] != nullptr && ggml_flash_attn_ext_get_hot_kv(tensor) != nullptr;
        if (has_hot_kv) {
            GGML_ASSERT(split_states_equal(src_ss[5], src_ss[1]));
        } else {
            GGML_ASSERT(tensor->src[5] == nullptr || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        // a relative position bias (ggml_flash_attn_ext_add_rel_pos): its table is split as q's heads are, the positions
        // are every device's
        if (tensor->src[6] != nullptr) {
            GGML_ASSERT(src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            ggml_backend_meta_split_state table_ss = src_ss[6];
            if (table_ss.axis == GGML_BACKEND_SPLIT_AXIS_1) {
                table_ss.axis = GGML_BACKEND_SPLIT_AXIS_2; // the heads, as they are q's axis 2
            }
            GGML_ASSERT(split_states_equal(table_ss, src_ss[0]));
            if (tensor->src[9]) {
                auto sink_ss = src_ss[9];
                if (sink_ss.axis == GGML_BACKEND_SPLIT_AXIS_0) {
                    sink_ss.axis = GGML_BACKEND_SPLIT_AXIS_2;
                }
                GGML_ASSERT(split_states_equal(sink_ss, src_ss[0]));
            }
        }
        // A mask with a row of its own a head (ne[2] the heads of q, as a relative position bias folded into it) is split
        // as q's heads are: each device masks its heads with their rows
        const bool mask_by_heads = tensor->src[3] != nullptr && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_2 && tensor->src[3]->ne[2] == tensor->src[0]->ne[2];
        GGML_ASSERT(!mask_by_heads || split_states_equal(src_ss[0], src_ss[3]));
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || mask_by_heads);

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        // with query sinks src[4] is the runs of the cells the rows see (ggml_flash_attn_ext_set_kv_runs), every device's
        GGML_ASSERT(tensor->src[4] == nullptr ||
                src_ss[4].axis == (tensor->src[9] ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_0));
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
    };

    auto handle_lightning_indexer = [&](
            const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_3) {
            return handle_batch_axes(src_ss, 3, {3, 3, 3, 3, 1, 2});
        }
        for (size_t i = 0; i < 4; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        // ggml_lightning_indexer_rows: every device reads the same keys through the same rows
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(tensor->src[5] == nullptr || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    auto handle_ssm_conv = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis) {
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
            }
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const ggml_backend_meta_src_splits & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    auto calculate_split_state = [&]() -> ggml_backend_meta_split_state {
        if (ggml_nelements(tensor) == 0) {
            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (tensor->op == GGML_OP_PAD && ggml_is_empty(tensor->src[0])) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (tensor->op == GGML_OP_VIEW && (tensor->flags & GGML_TENSOR_FLAG_META)) {
            const auto source = ggml_backend_meta_cached_split(tensor->src[0], true).first;
            GGML_ASSERT(source.axis == GGML_BACKEND_SPLIT_AXIS_2 && source.n_segments == 1 && source.nr[0] == 1);
            ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_3, {0}, {1}, 1};
            int64_t total = 0;
            for (size_t j = 0; j < GGML_BACKEND_META_MAX_DEVICES; ++j) {
                const uint32_t packed = uint32_t(tensor->op_params[j]);
                GGML_ASSERT(j < n_bufs || packed == 0);
                ret.ne[j] = packed & UINT16_MAX;
                if (j < n_bufs) { GGML_ASSERT((packed >> 16) + ret.ne[j] <= source.ne[j]); }
                total += ret.ne[j];
            }
            GGML_ASSERT(total == tensor->ne[3]);
            return ret;
        }
        if ((tensor->flags & GGML_TENSOR_FLAG_META) && (tensor->op == GGML_OP_NONE || tensor->op == GGML_OP_RESHAPE)) {
            if (tensor->op == GGML_OP_RESHAPE) {
                GGML_ASSERT(ggml_backend_meta_cached_split(tensor->src[0], true).first.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            uint32_t params[GGML_BACKEND_META_MAX_DEVICES];
            memcpy(params, tensor->op_params, sizeof(params));
            ggml_backend_meta_split_state ret = {ggml_backend_meta_split_axis(params[0] >> 30), {0}, {1}, 1};
            params[0] &= 0x3fffffff;
            int64_t total = 0;
            for (size_t j = 0; j < GGML_BACKEND_META_MAX_DEVICES; ++j) {
                GGML_ASSERT(j < n_bufs || params[j] == 0);
                ret.ne[j] = params[j];
                total += params[j];
            }
            GGML_ASSERT(total == tensor->ne[ret.axis]);
            return ret;
        }
        if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && tensor->view_src == nullptr) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
            const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
            ggml_backend_meta_split_state ret = dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud);
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
                int64_t ne_sum = 0;
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                        ne_sum += ret.ne[s*n_bufs + j] * ret.nr[s];
                    }
                }
                GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                GGML_ASSERT(ret.n_segments == 1);
                GGML_ASSERT(ret.nr[0] == 1);
            }
            return ret;
        }

        if (tensor->op == GGML_OP_VIEW && meta_expert_banks(tensor)) {
            GGML_ASSERT(n_bufs == 4 && tensor->view_src && meta_expert_banks(tensor->view_src));
            const bool bonus = meta_expert_bonus(tensor);
            const int axis = bonus ? 2 : meta_expert_width_axis(tensor);
            const unsigned repeat = !bonus && axis == 1 ? 2 : 1;
            ggml_backend_meta_split_state bank = {ggml_backend_meta_split_axis(axis), {0}, {repeat}, 1};
            std::fill_n(bank.ne, n_bufs, tensor->ne[axis]/(n_bufs*repeat));
            return bank;
        }
        if ((tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_NONE) && tensor->view_src != nullptr && !ggml_backend_meta_has_stream_view(tensor->src[0])) {
            ggml_backend_meta_view_layout layout;
            const auto * root = ggml_backend_meta_view_base(tensor);
            const auto root_split = ggml_backend_meta_cached_split(root, true).first;
            if (ggml_backend_meta_slice_view(tensor, root_split, n_bufs, owned_rows(root), layout)) { return layout.split; }
        }

        static const ggml_backend_meta_split_state unknown = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        ggml_backend_meta_src_splits src_ss;
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                src_ss.states[i] = &unknown;
                continue;
            }
            src_ss.states[i] = &ggml_backend_meta_cached_split(tensor->src[i], /*assume_sync =*/ true).first;
            if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                GGML_ABORT("unknown split for %s (%s) source %zu %s (%s) [%lld,%lld,%lld,%lld]",
                    tensor->name, ggml_op_name(tensor->op), i, tensor->src[i]->name, ggml_op_name(tensor->src[i]->op),
                    (long long) tensor->src[i]->ne[0], (long long) tensor->src[i]->ne[1],
                    (long long) tensor->src[i]->ne[2], (long long) tensor->src[i]->ne[3]);
            }
        }

        if ((tensor->flags & GGML_TENSOR_FLAG_META) && (tensor->op == GGML_OP_GET_ROWS || tensor->op == GGML_OP_SET_ROWS)) {
            const bool write = tensor->op == GGML_OP_SET_ROWS;
            const auto normalize = [&](size_t i, ggml_backend_meta_split_axis axis) {
                auto state = src_ss[i];
                if (state.axis != axis) {
                    GGML_ASSERT(state.axis >= 0 && state.axis < GGML_MAX_DIMS && state.n_segments == 1 && state.nr[0] == 1);
                    for (size_t j = 0; j < n_bufs; ++j) {
                        GGML_ASSERT(state.ne[j] == 0 || state.ne[j] == tensor->src[i]->ne[state.axis]);
                        state.ne[j] = state.ne[j] ? tensor->src[i]->ne[axis] : 0;
                    }
                    state.axis = axis;
                }
                return state;
            };
            const auto cache = normalize(write ? 2 : 0, GGML_BACKEND_SPLIT_AXIS_1);
            const auto indices = normalize(1, GGML_BACKEND_SPLIT_AXIS_0);
            GGML_ASSERT(cache.axis == GGML_BACKEND_SPLIT_AXIS_1 && cache.n_segments == 1 && cache.nr[0] == 1);
            GGML_ASSERT(indices.axis == GGML_BACKEND_SPLIT_AXIS_0 && indices.n_segments == 1 && indices.nr[0] == 1);
            const auto rows = write ? normalize(0, GGML_BACKEND_SPLIT_AXIS_1) : indices;
            GGML_ASSERT(rows.n_segments == 1 && rows.nr[0] == 1);
            for (size_t j = 0; j < n_bufs; ++j) {
                GGML_ASSERT(indices.ne[j] == 0 || cache.ne[j] > 0);
                if (write) { GGML_ASSERT(rows.ne[j] == indices.ne[j]); }
            }
            auto ret = write ? cache : indices;
            ret.axis = GGML_BACKEND_SPLIT_AXIS_1;
            return ret;
        }

        if (tensor->op == GGML_OP_KPOOL_MASK && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2) {
            const int mode = ggml_get_op_params_i32(tensor, 0);
            const bool indices = mode == GGML_KPOOL_MASK_INDICES && ggml_get_op_params_i32(tensor, 2) > 0;
            GGML_ASSERT(mode >= GGML_KPOOL_MATERIALIZE_FACTS || indices);
            // Resident slots cover the whole cache; the rows select only this ubatch's device-local slots.
            auto ret = src_ss[1];
            ret.axis = mode == GGML_KPOOL_MATERIALIZE_BIAS ? GGML_BACKEND_SPLIT_AXIS_2 :
                mode == GGML_KPOOL_MATERIALIZE_FACTS || indices ? GGML_BACKEND_SPLIT_AXIS_3 : GGML_BACKEND_SPLIT_AXIS_1;
            for (size_t j = 0; j < n_bufs; ++j) { GGML_ASSERT(ret.ne[j] == 0 || src_ss[0].ne[j] > 0); }
            return ret;
        }

        if (tensor->op == GGML_OP_TOP_K_CANDIDATES) {
            GGML_ASSERT(!tensor->src[1] || src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(!tensor->src[2] || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(!tensor->src[3] || (src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                    (src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0 || ggml_get_op_params_i32(tensor, 4) != TOPK_LOCAL)));
            auto ret = src_ss[0];
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_0) {
                GGML_ASSERT(ret.n_segments == 1 && ret.nr[0] == 1);
                GGML_ASSERT(tensor->ne[1] == int64_t(n_bufs));
                ret.axis = GGML_BACKEND_SPLIT_AXIS_1;
                // Keep one part even on an empty rank: its kernel writes invalid records.
                for (size_t j = 0; j < n_bufs; ++j) { ret.ne[j] = 1; }
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_1) {
                GGML_ASSERT(ret.n_segments == 1 && ret.nr[0] == 1);
                ret.axis = GGML_BACKEND_SPLIT_AXIS_2;
            } else {
                GGML_ASSERT(ret.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return ret;
        }

        // A complete tensor on one device stays local even when a reshape removes its singleton split axis.
        if (!(tensor->flags & GGML_TENSOR_FLAG_META) && tensor->op != GGML_OP_MUL_MAT_ID && tensor->op != GGML_OP_PAD &&
                (tensor->op != GGML_OP_SET_ROWS || src_ss[2].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED)) {
            int owner = -1;
            bool local = true;
            for (size_t i = 0; i < GGML_MAX_SRC && local; ++i) {
                if (!tensor->src[i] || tensor->src[i] == tensor || src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) { continue; }
                const auto & ss = src_ss[i];
                if (!owned_rows(tensor->src[i]) || ss.axis < 0 || ss.axis >= GGML_MAX_DIMS || ss.n_segments != 1 || ss.nr[0] != 1) { local = false; break; }
                int source_owner = -1;
                for (size_t j = 0; j < n_bufs; ++j) {
                    if (ss.ne[j] == 0) { continue; }
                    if (source_owner >= 0 || ss.ne[j] != tensor->src[i]->ne[ss.axis]) { local = false; break; }
                    source_owner = j;
                }
                if (source_owner < 0 || (owner >= 0 && owner != source_owner)) { local = false; }
                owner = source_owner;
            }
            if (local && owner >= 0) {
                const int axis = std::max(1, ggml_n_dims(tensor) - 1);
                ggml_backend_meta_split_state ret = {ggml_backend_meta_split_axis(axis), {0}, {1}, 1};
                ret.ne[owner] = tensor->ne[axis];
                return ret;
            }
        }

        if (tensor->op == GGML_OP_GATED_DELTA_NET && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_3) {
            handle_batch_axes(src_ss, 1, {3, 3, 3, 3, 3, 3, -1});
            for (int i = 1; i < 6; ++i) { GGML_ASSERT(split_states_equal(src_ss[0], src_ss[i])); }
            // The kernel packs all token rows, then K slot-major state snapshots.
            ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1, uint32_t(tensor->op_params[0])}, 2};
            for (size_t j = 0; j < n_bufs; ++j) {
                ret.ne[j] = tensor->src[2]->ne[2]*src_ss[0].ne[j];
                ret.ne[n_bufs + j] = tensor->src[2]->ne[0]*src_ss[0].ne[j];
            }
            return ret;
        }

        ggml_backend_meta_split_state split_state;
        switch (tensor->op) {
            case GGML_OP_NONE: {
                if (tensor->view_src != nullptr) {
                    // full-tensor view created with ggml_view_tensor, transparent for the split state
                    split_state = ggml_backend_meta_get_split_state(tensor->view_src, assume_sync);
                } else {
                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                }
            } break;
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS:
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_ARGMAX:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_NORM_CLIP: {
                // per row, its scale broadcast over the rows as a MUL's src1
                split_state = tensor->src[1] ? handle_bin_bcast(src_ss) : handle_per_row(src_ss);
                GGML_ASSERT(split_state.axis != GGML_BACKEND_SPLIT_AXIS_0);
            } break;
            case GGML_OP_ATTN_RES_MIX: {
                // a token's sources and the queries whole on every device
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_MOE_EXPERT_BANKS: {
                GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                GGML_ASSERT(src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                if (tensor->src[0] != nullptr && meta_expert_banks(tensor->src[0])) {
                    // rotated META_EXPERT_BANKS banks
                    GGML_ASSERT(!meta_expert_bonus(tensor->src[0]));
                    GGML_ASSERT(meta_expert_bonus(tensor->src[1]));
                    GGML_ASSERT(meta_expert_banks(tensor->src[2]) && !meta_expert_bonus(tensor->src[2]));
                    GGML_ASSERT(meta_expert_bonus(tensor->src[3]));
                    split_state = {GGML_BACKEND_SPLIT_AXIS_LOCAL, {0}, {1}, 1};
                    break;
                }
                // hot/cold disjoint-range banks as regular meta tensors
                const bool mirrored = src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                                      src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                const bool hidden = src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 &&
                                    src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_0;
                const bool experts = src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                                     src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2 && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_2;
                GGML_ASSERT(mirrored || hidden || experts);
                if (experts) {
                    // the per-rank offset assumes contiguous per-rank chunks
                    for (int i = 0; i < 4; ++i) { GGML_ASSERT(src_ss[i].n_segments == 1 && src_ss[i].nr[0] == 1); }
                }
                if (hidden) {
                    // per rank the gate/up slice is twice the down projection's rows
                    for (size_t j = 0; j < n_bufs; ++j) {
                        int64_t gu0 = 0, gu1 = 0, dn0 = 0, dn1 = 0;
                        for (size_t seg = 0; seg < src_ss[0].n_segments; ++seg) {
                            gu0 += src_ss[0].ne[seg*n_bufs + j]*src_ss[0].nr[seg];
                            gu1 += src_ss[1].ne[seg*n_bufs + j]*src_ss[1].nr[seg];
                            dn0 += src_ss[2].ne[seg*n_bufs + j]*src_ss[2].nr[seg];
                            dn1 += src_ss[3].ne[seg*n_bufs + j]*src_ss[3].nr[seg];
                        }
                        GGML_ASSERT(gu0 == 2*dn0 && gu1 == 2*dn1);
                    }
                }
                split_state = {mirrored ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_LOCAL, {0}, {1}, 1};
            } break;
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat(src_ss);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT: {
                if (tensor->flags & GGML_TENSOR_FLAG_META) {
                    GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_LOCAL);
                    split_state = {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
                } else {
                    split_state = handle_reshape(src_ss);
                }
            } break;
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS: {
                split_state = handle_get_rows(src_ss);
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_2D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_POOL_1D:
            case GGML_OP_POOL_2D:
            case GGML_OP_POOL_2D_BACK:
            case GGML_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARANGE: {
                // no sources, every device computes the full range
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT_SPARSE:
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SSM_CONV:
            case GGML_OP_SHORT_CONV: {
                // the window and the taps decide the split; the dynamic taps follow the channels' heads
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN:
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7:
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_DSV4_HC_COMB: {
                split_state = src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 ? handle_batch_axes(src_ss, 2, {1, -1, -1}) :
                    handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_DSV4_HC_PRE: {
                split_state = src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 ? handle_batch_axes(src_ss, 1, {2, 1}) :
                    handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_DSV4_HC_POST: {
                split_state = src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 ? handle_batch_axes(src_ss, 2, {1, 2, 1, 2}) :
                    handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_DSV4_HC_WEIGHTS: {
                split_state = src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 ? handle_batch_axes(src_ss, 1, {1, -1, -1}) :
                    handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_KPOOL_MASK: {
                split_state = src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_3 ? handle_batch_axes(src_ss, 3, {3, 2}) :
                    handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_TOP_K_MASK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            case GGML_OP_GLU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            } break;
        }
        if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
            bool first_src_split_by_axis = true;
            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    if (split_state.n_segments > 1) {
                        split_state.nr[0] = 1;
                        split_state.n_segments = 1;
                    }
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            if (split_state.ne[j] % div != 0) {
                                char segbuf[256];
                                int segpos = 0;
                                for (size_t s = 0; s < src_ss[i].n_segments && segpos < 200; s++) {
                                    segpos += snprintf(segbuf + segpos, sizeof(segbuf) - segpos, "%s[%lld]*%u",
                                        s > 0 ? "+" : "", (long long) src_ss[i].ne[s*n_bufs + j],
                                        src_ss[i].nr[s]);
                                }
                                char chainbuf[512];
                                int chainpos = 0;
                                // names/ops/dims only: calling back into the split computer here
                                // recursed without bound (its cache is being filled by this walk)
                                const ggml_tensor * anc = tensor;
                                for (int depth = 0; depth < 6 && anc != nullptr && chainpos < 430; depth++) {
                                    chainpos += snprintf(chainbuf + chainpos, sizeof(chainbuf) - chainpos,
                                        "%s%s:%s[%lld]", depth > 0 ? " <- " : "",
                                        anc->name, ggml_op_name(anc->op), (long long) anc->ne[0]);
                                    anc = anc->src[0] == anc ? nullptr : anc->src[0];
                                }
                                GGML_ABORT("tensor split ratio is not integral: node=%s op=%s dst=[%lld,%lld,%lld,%lld] dstaxis=%d src%zu=[%lld,%lld,%lld,%lld] axis=%d segs=%s num=%lld den=%lld chain=%s",
                                    tensor->name, ggml_op_name(tensor->op),
                                    (long long) tensor->ne[0], (long long) tensor->ne[1],
                                    (long long) tensor->ne[2], (long long) tensor->ne[3],
                                    split_state.axis, i,
                                    (long long) tensor->src[i]->ne[0], (long long) tensor->src[i]->ne[1],
                                    (long long) tensor->src[i]->ne[2], (long long) tensor->src[i]->ne[3],
                                    src_ss[i].axis, segbuf, (long long) split_state.ne[j], (long long) div,
                                    chainbuf);
                            }
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        GGML_ASSERT(split_state.ne[j]*split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis]
                                                                 == sum * tensor->ne[split_state.axis]);
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }
        return split_state;
    };

    const auto state = calculate_split_state();
    bool is_owned = false;
    if (state.axis >= 0 && state.axis < GGML_MAX_DIMS) {
        is_owned = (tensor->flags & GGML_TENSOR_FLAG_META) &&
            (tensor->op == GGML_OP_NONE || tensor->op == GGML_OP_RESHAPE || tensor->op == GGML_OP_VIEW);
        for (const auto * source : tensor->src) {
            if (source != tensor) { is_owned = is_owned || owned_rows(source); }
        }
    }
    auto & cached = buf_ctx->split_state_cache.get_or_insert(tensor, assume_sync);
    cached.first = state;
    cached.owned_rows = is_owned;
    if (buf_ctx->measure_epoch == 0) {
        memcpy(cached.second, tensor, sizeof(cached.second));
    }
    if (buf_ctx->debug > 0) {
        const auto describe = [&](const ggml_backend_meta_split_state & s) {
            std::string rows;
            for (size_t seg = 0; seg < s.n_segments; ++seg) {
                for (size_t rank = 0; rank < n_bufs; ++rank) {
                    if (seg || rank) {
                        rows += rank ? ", " : "; ";
                    }
                    rows += std::to_string(s.ne[seg*n_bufs + rank]) + "x" + std::to_string(s.nr[seg]);
                }
            }
            return rows;
        };
        std::string srcs_info;
        for (const auto * src : tensor->src) {
            if (!src || src == tensor) {
                continue;
            }
            if (!srcs_info.empty()) {
                srcs_info += ", ";
            }
            const auto & s = ggml_backend_meta_cached_split(src, true).first;
            srcs_info += std::string(src->name) + "[" + ggml_op_name(src->op) + ", " +
                ggml_backend_meta_split_axis_name(s.axis) + ", {" + describe(s) + "}]";
        }
        GGML_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]\n", srcs_info.c_str(), tensor->name, ggml_op_name(tensor->op),
            ggml_backend_meta_split_axis_name(state.axis), describe(state).c_str());
    }

    const ggml_backend_meta_split_state & ret = cached.first;
    GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_NONE);
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        assert(ne_ret == tensor->ne[int(ret.axis)]);
    }
#endif // NDEBUG
    return ret;
}

// A view whose storage is in a host buffer, a CPU split's leaf or output that the scheduler placed in this backend's
// graph: s_copy_main's view, or glm5next's reshape of the token embeddings (the get_rows runs on the CPU). It computes
// nothing and has no simple tensors; each device's graph takes the view itself and reads the host data through it.
static bool ggml_backend_meta_is_host_view(const ggml_tensor * node) {
    return node->view_src != nullptr && ggml_backend_buffer_is_host(node->view_src->buffer);
}

static const ggml_backend_meta_split_state & ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync) {
    // [TAG_META_HOST_VIEWS]
    // TODO: technically, this check should not be needed if the backend scheduler correctly prevents assigning
    //       such host-buffer views to the meta backend. figure out how to update the scheduler logic to achieve that
    //       ref: https://github.com/ggml-org/llama.cpp/pull/30217
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        GGML_ASSERT(ggml_backend_meta_is_host_view(tensor));

        // the view is not allocated in the meta buffer, it is not split across the sub-devices
        static const ggml_backend_meta_split_state host_view = { GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1 };
        return host_view;
    }

    if (const auto * cached = ggml_backend_meta_find_split(tensor, assume_sync)) { return cached->first; }

    const auto find_missing = [](const ggml_tensor * node) -> const ggml_tensor * {
        const auto * ctx = (const ggml_backend_meta_buffer_context *) node->buffer->context;
        const bool explicit_layout = (node->flags & GGML_TENSOR_FLAG_META) &&
            (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE);
        const bool terminal = ggml_nelements(node) == 0 || (node->op == GGML_OP_PAD && ggml_is_empty(node->src[0])) ||
            (explicit_layout && node->op == GGML_OP_NONE);
        const bool from_callback = ggml_backend_buffer_get_usage(node->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && !node->view_src;
        const ggml_tensor * missing = nullptr;

        // A header mismatch can clear states completed earlier in this walk. Recheck dependencies after each descent.
        if (!terminal || ctx->debug > 0) {
            const int n_src = explicit_layout && ctx->debug == 0 ? 1 : GGML_MAX_SRC;
            for (int i = 0; i < n_src; ++i) {
                const auto * source = node->src[i];
                if (!source || source == node || (from_callback && !ggml_backend_buffer_is_meta(source->buffer))) { continue; }
                if (!ggml_backend_meta_find_split(source, true)) { missing = source; break; }
            }
            if (!missing && (node->op == GGML_OP_VIEW || node->op == GGML_OP_NONE) && node->view_src && !explicit_layout) {
                const auto * root = ggml_backend_meta_view_base(node);
                if (!ggml_backend_meta_find_split(root, true)) { missing = root; }
            }
        }
        return missing;
    };

    if (!find_missing(tensor)) {
        return ggml_backend_meta_calculate_split_state(tensor, assume_sync);
    }

    using key_type = std::pair<const ggml_tensor *, bool>;
    std::vector<key_type> pending = {{tensor, assume_sync}};
    std::map<key_type, size_t> visiting = {{pending.back(), 0}};
    while (!pending.empty()) {
        const auto key = pending.back();
        const auto * node = key.first;
        if (ggml_backend_meta_find_split(node, key.second)) {
            visiting.erase(key);
            pending.pop_back();
            continue;
        }

        if (const auto * missing = find_missing(node)) {
            const key_type dependency = {missing, true};
            if (const auto it = visiting.find(dependency); it != visiting.end()) {
                std::string path;
                const size_t start = std::max(it->second, pending.size() > 8 ? pending.size() - 8 : 0);
                for (size_t i = start; i < pending.size(); ++i) {
                    if (!path.empty()) { path += " -> "; }
                    path += std::string(pending[i].first->name) + ":" + ggml_op_name(pending[i].first->op);
                }
                GGML_ABORT("cycle in Meta split dependencies: %s -> %s:%s", path.c_str(), missing->name, ggml_op_name(missing->op));
            }
            visiting.emplace(dependency, pending.size());
            pending.push_back(dependency);
            continue;
        }

        ggml_backend_meta_calculate_split_state(node, key.second);
        visiting.erase(key);
        pending.pop_back();
    }
    return ggml_backend_meta_cached_split(tensor, assume_sync).first;
}

ggml_tensor * ggml_backend_meta_mirrored_tensor(const ggml_tensor * tensor, ggml_backend_dev_t dev) {
    if (tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer) ||
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        return nullptr;
    }
    for (size_t j = 0; j < ggml_backend_meta_buffer_n_bufs(tensor->buffer); ++j) {
        ggml_backend_buffer_t simple = ggml_backend_meta_buffer_simple_buffer(tensor->buffer, j);
        if (ggml_backend_buft_get_device(ggml_backend_buffer_get_type(simple)) == dev) {
            return ggml_backend_meta_buffer_simple_tensor(tensor, j);
        }
    }
    return nullptr;
}

// A pad along the axis its source is split by gathers the source. Each device pads its own slice out to the whole
// tensor, with zeros where the other devices' slices go (ggml_backend_meta_buffer_make_simple_tensors); the gather after
// it (the backends' allgather, or ggml_backend_meta_graph_compute's own) puts every slice on every device, bit for bit,
// so the result is mirrored: what one device's pad of the whole source makes. Sampling uses it for split logits.
static bool ggml_backend_meta_is_gather(const ggml_tensor * tensor) {
    if (tensor->op != GGML_OP_PAD || tensor->src[0] == nullptr || tensor->src[0]->buffer == nullptr ||
            !ggml_backend_buffer_is_meta(tensor->src[0]->buffer)) {
        return false;
    }
    const int axis = ggml_backend_meta_get_split_state(tensor->src[0], /*assume_sync =*/ true).axis;
    return axis >= 0 && axis < GGML_MAX_DIMS &&
        ((tensor->flags & GGML_TENSOR_FLAG_META) ||
         ggml_get_op_params_i32(tensor, 2*axis + 0) != 0 || ggml_get_op_params_i32(tensor, 2*axis + 1) != 0);
}

static void * ggml_backend_meta_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}

// Makes the simple tensors of a meta tensor, the one of simple buffer j in the context ctx_of(j).
template <typename ctx_of_t>
static void ggml_backend_meta_buffer_make_simple_tensors(
        ggml_tensor * tensor, const ctx_of_t & ctx_of, std::vector<ggml_tensor *> & simple_tensors) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    const size_t n_simple_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ true);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || split_state.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(split_state.n_segments <= 16);

    int split_dim = split_state.axis;
    int64_t ne[GGML_MAX_DIMS];
    size_t  nb[GGML_MAX_DIMS];
    for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
        ne[k] = tensor->ne[k];
        nb[k] = tensor->nb[k];
    }

    // a gather: device j pads before its slice by the slices before it, and after it by the ones after it
    const bool gather = ggml_backend_meta_is_gather(tensor);
    ggml_backend_meta_split_state split_state_gather = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    if (gather) {
        split_state_gather = ggml_backend_meta_get_split_state(tensor->src[0], /*assume_sync =*/ true);
    }
    int64_t gather_offset = 0;
    ggml_backend_meta_split_state candidate_split = {};
    if (tensor->op == GGML_OP_TOP_K_CANDIDATES) {
        candidate_split = ggml_backend_meta_get_split_state(tensor->src[0], true);
    }
    const bool candidates = tensor->op == GGML_OP_TOP_K_CANDIDATES && candidate_split.axis == GGML_BACKEND_SPLIT_AXIS_0;
    int64_t candidate_offset = 0;
    const bool scatter = tensor->op == GGML_OP_RESHAPE && (tensor->flags & GGML_TENSOR_FLAG_META);
    const bool stream_view = tensor->op == GGML_OP_VIEW && (tensor->flags & GGML_TENSOR_FLAG_META);
    const bool local_view = tensor->op == GGML_OP_VIEW && ggml_backend_meta_has_stream_view(tensor->src[0]);
    int64_t scatter_offset = 0;
    int64_t expert_offset = 0;
    int64_t bank_base_offset = 0;
    int64_t bank_bonus_offset = 0;
    ggml_backend_meta_view_layout view_layout;
    const bool expert_bank = tensor->op == GGML_OP_VIEW && meta_expert_banks(tensor);
    const bool sliced_view = (tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_NONE) && !expert_bank && !stream_view && !local_view && tensor->view_src != nullptr &&
        ggml_backend_meta_slice_view(tensor, ggml_backend_meta_get_split_state(ggml_backend_meta_view_base(tensor), true), n_simple_bufs,
            ggml_backend_meta_owns_rows(ggml_backend_meta_view_base(tensor)), view_layout);

    simple_tensors.clear();
    simple_tensors.reserve(n_simple_bufs);
    for (size_t j = 0; j < n_simple_bufs; j++) {
        ggml_context          * simple_ctx = ctx_of(j);
        ggml_backend_buffer_t   simple_buf = buf_ctx->bufs[j].get();

        if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            // TODO: the following assert fails for llama-parallel even though the results are correct:
            // GGML_ASSERT(ggml_is_contiguously_allocated(tensor));
            ne[split_dim] = 0;
            for (size_t s = 0; s < split_state.n_segments; s++) {
                ne[split_dim] += split_state.ne[s*n_simple_bufs + j] * split_state.nr[s];
            }
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                // A dim of extent 1 has the stride of the dim after it, so equal strides are ordered by dim: when the
                // split dim itself has extent 1 (one head split two ways) the dims after it are outer and scale too.
                if (tensor->nb[i] > tensor->nb[split_dim] || (tensor->nb[i] == tensor->nb[split_dim] && i > split_dim)) {
                    nb[i] = tensor->nb[i] * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }

        ggml_tensor * t_ij = ggml_new_tensor(simple_ctx, tensor->type, GGML_MAX_DIMS, ne);
        t_ij->op = tensor->op;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags = tensor->flags;
        if (tensor->op == GGML_OP_GET_ROWS || tensor->op == GGML_OP_SET_ROWS) { t_ij->flags &= ~GGML_TENSOR_FLAG_META; }
        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        if (candidates) {
            ggml_set_op_params_i32(t_ij, 0, int32_t(candidate_offset));
            ggml_set_op_params_i32(t_ij, 5, int32_t(j));
            candidate_offset += candidate_split.ne[j];
        } else if (tensor->op == GGML_OP_TOP_K_CANDIDATES && (tensor->src[1] || tensor->src[2] || tensor->src[3]) && candidate_split.axis == GGML_BACKEND_SPLIT_AXIS_1) {
            ggml_set_op_params_i32(t_ij, 3, int32_t(candidate_offset));
            candidate_offset += candidate_split.ne[j];
        }
        if (gather) {
            const int     axis  = split_state_gather.axis;
            const int64_t ne_j  = split_state_gather.ne[j];
            const int64_t after = tensor->src[0]->ne[axis] - gather_offset - ne_j;
            ggml_set_op_params_i32(t_ij, 2*axis + 0, ggml_get_op_params_i32(tensor, 2*axis + 0) + (int32_t) gather_offset);
            ggml_set_op_params_i32(t_ij, 2*axis + 1, ggml_get_op_params_i32(tensor, 2*axis + 1) + (int32_t) after);
            gather_offset += ne_j;
        }
        ggml_set_name(t_ij, tensor->name);
        t_ij->buffer = simple_buf;
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (t_ij->view_src != nullptr && ggml_backend_buffer_is_meta(t_ij->view_src->buffer)) {
            t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j);
            if (expert_bank) {
                t_ij->view_offs = tensor->view_offs/n_simple_bufs;
                t_ij->flags &= ~GGML_TENSOR_FLAG_META_EXPERT_BANKS;
            } else if (stream_view) {
                t_ij->view_offs = (uint32_t(tensor->op_params[j]) >> 16)*tensor->src[0]->nb[2];
                memset(t_ij->op_params, 0, sizeof(t_ij->op_params));
                memcpy(t_ij->op_params, &t_ij->view_offs, sizeof(t_ij->view_offs));
                t_ij->flags &= ~GGML_TENSOR_FLAG_META;
            } else if (local_view) {
                t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->src[0], j);
                t_ij->view_offs -= tensor->src[0]->view_offs;
                memcpy(t_ij->op_params, &t_ij->view_offs, sizeof(t_ij->view_offs));
            } else if (tensor->op == GGML_OP_SET_ROWS && (tensor->flags & GGML_TENSOR_FLAG_META)) {
                t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->src[2], j);
                t_ij->view_offs = 0;
            } else if (sliced_view) {
                t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(ggml_backend_meta_view_base(tensor), j);
                t_ij->view_offs = view_layout.offsets[j];
            } else if (scatter) {
                t_ij->view_offs += scatter_offset * tensor->nb[split_dim];
                scatter_offset += split_state.ne[j];
                memset(t_ij->op_params, 0, sizeof(t_ij->op_params));
            } else if (tensor->op == GGML_OP_RESHAPE || tensor->op == GGML_OP_PERMUTE || tensor->op == GGML_OP_TRANSPOSE) {
                t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->src[0], j);
                t_ij->view_offs = 0;
            } else if (t_ij->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
                GGML_ASSERT(tensor->ne[split_dim] != 0);
                const int split_dim_view_src = ggml_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true).axis;
                GGML_ASSERT(split_dim_view_src >= 0 && split_dim_view_src < GGML_MAX_DIMS);

                // The offset can be internal to the data split, in those cases the view offset should not be scaled.
                // If however, the offset is larger than the data split then it needs to be scaled proportionally.
                bool split_internal_offset = t_ij->view_offs <= tensor->view_src->nb[split_dim_view_src];
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                    if (tensor->view_offs <= dim_size && dim_size < tensor->nb[split_dim]) {
                        split_internal_offset = true;
                        break;
                    }
                }
                if (!split_internal_offset) {
                    t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }
        if (t_ij->view_src) {
            // Fold the device's view onto its root, after each device's stream offset where there is one. A permute of a
            // cache view points at the view's device tensor above; left there, two permuted views of one cache at one
            // offset, K and V of an absorbed attention, no longer alias on the device while the meta tensors that sized
            // its buffers do.
            while (t_ij->view_src->view_src) {
                t_ij->view_offs += t_ij->view_src->view_offs;
                t_ij->view_src = t_ij->view_src->view_src;
            }
            if (t_ij->op == GGML_OP_VIEW) { memcpy(t_ij->op_params, &t_ij->view_offs, sizeof(t_ij->view_offs)); }
        }
        // A device tensor of a view points at its root with the folded offset, whatever views it came through: the
        // backends tell two views of one tensor apart by view_src and view_offs, as the CUDA attention does to read V
        // from K's rows (ggml_cuda_fattn_V_same_as_K), and the meta tensor that sized their buffers has the root.
        GGML_ASSERT(t_ij->view_src == nullptr || t_ij->view_src->view_src == nullptr);
        // TODO: revisit once the graph allocator has been refactored, see https://github.com/ggml-org/llama.cpp/pull/25051#issuecomment-4842873396
        ggml_backend_buffer_t init_buf = simple_buf;
        if (t_ij->view_src != nullptr) {
            t_ij->data = t_ij->view_src->data ? (char *) t_ij->view_src->data + t_ij->view_offs : nullptr;
            // views inherit the source slice's concrete sub-buffer (issue 22197)
            if (tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer)
                    && t_ij->view_src->buffer != nullptr) {
                t_ij->buffer = t_ij->view_src->buffer;
                init_buf     = t_ij->view_src->buffer;
            }
        } else if (simple_buf != nullptr) {
            if (ggml_backend_buffer_is_multi_buffer(simple_buf)) {
                GGML_ABORT("multi buffers are not supported by the meta backend");
            }
            t_ij->data = (char *) ggml_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(ggml_backend_buffer_get_base(tensor->buffer));
        }

        if (init_buf) {
            // the backend that owns the buffer will set .extra
            ggml_backend_buffer_init_tensor(init_buf, t_ij);
        } else {
            t_ij->extra = tensor->extra;
        }

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            t_ij->src[i] = tensor->src[i];
            if (tensor->src[i] == tensor) {
                t_ij->src[i] = t_ij;
            } else if (t_ij->src[i] != nullptr && ggml_backend_buffer_is_meta(t_ij->src[i]->buffer)) {
                t_ij->src[i] = ggml_backend_meta_buffer_simple_tensor(tensor->src[i], j);
            }
        }

        if (tensor->op == GGML_OP_MOE_EXPERT_BANKS) {
            if (tensor->src[0] != nullptr && meta_expert_banks(tensor->src[0])) {
                ggml_moe_expert_banks_set_bonus_range(t_ij, (int32_t) j, (int32_t) n_simple_bufs);
            } else {
                // hot/cold banks as regular meta tensors: offset the global expert ids per rank when split along the expert axis
                const bool expert_axis = ggml_backend_meta_get_split_state(tensor->src[0], /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_2;
                if (expert_axis) {
                    const int32_t base_stride  = std::max<int32_t>(1, ggml_get_op_params_i32(t_ij, 5));
                    const int32_t bonus_stride = std::max<int32_t>(1, ggml_get_op_params_i32(t_ij, 3));
                    ggml_set_op_params_i32(t_ij, 4, ggml_get_op_params_i32(t_ij, 4) + (int32_t) bank_base_offset * base_stride);
                    ggml_set_op_params_i32(t_ij, 2, ggml_get_op_params_i32(t_ij, 2) + (int32_t) bank_bonus_offset * bonus_stride);
                }
                bank_base_offset  += t_ij->src[0] != nullptr ? t_ij->src[0]->ne[2] : 0;
                bank_bonus_offset += t_ij->src[1] != nullptr ? t_ij->src[1]->ne[2] : 0;
            }
        } else if (tensor->op == GGML_OP_MUL_MAT_ID && meta_expert_bonus(tensor->src[0])) {
            ggml_mul_mat_id_set_strided_expert_range(t_ij, (int32_t) j, (int32_t) tensor->src[0]->ne[2], (int32_t) n_simple_bufs);
        } else if (tensor->op == GGML_OP_MUL_MAT_ID && split_dim == GGML_BACKEND_SPLIT_AXIS_LOCAL &&
                !(tensor->flags & GGML_TENSOR_FLAG_META)) {
            if (ggml_get_op_params_i32(tensor, 2) > 0) {
                // the meta op carries a pre-set range: keep its total and offset the first expert per device
                const int32_t pre_first  = ggml_get_op_params_i32(tensor, 1);
                const int32_t pre_total  = ggml_get_op_params_i32(tensor, 2);
                const int32_t pre_stride = ggml_get_op_params_i32(tensor, 4);
                if (pre_stride > 1) {
                    ggml_mul_mat_id_set_strided_expert_range(t_ij, pre_first + (int32_t) expert_offset * pre_stride, pre_total, pre_stride);
                } else {
                    ggml_mul_mat_id_set_expert_range(t_ij, pre_first + (int32_t) expert_offset, pre_total);
                }
            } else {
                ggml_mul_mat_id_set_expert_range(t_ij, expert_offset, tensor->src[0]->ne[2]);
            }
            expert_offset += t_ij->src[0]->ne[2];
            if (simple_buf) {
                const auto device = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
                const auto * dev_ctx = (const ggml_backend_meta_device_context *) device->context;
                GGML_ASSERT(ggml_backend_dev_supports_op(dev_ctx->simple_devs[j], t_ij));
            }
        }
        simple_tensors.push_back(t_ij);
    }

    // Empty sources skip computation, except gathers and candidates which must write padding.
    for (int i = 0; i < GGML_MAX_SRC && !gather && !candidates; i++) {
        if (tensor->src[i] == nullptr || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            continue;
        }

        const ggml_backend_meta_split_state split_state_src = ggml_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true);
        if (split_state_src.axis < 0 || split_state_src.axis >= GGML_MAX_DIMS) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            int64_t ne_sum = 0;
            for (size_t s = 0; s < split_state_src.n_segments; s++) {
                ne_sum += split_state_src.ne[s*n_simple_bufs + j] * split_state_src.nr[s];
            }
            if (ne_sum == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    ggml_backend_meta_simple_tensor_container & stc = buf_ctx->stc_static;
    if (!stc.simple_tensors.empty()) {
        const auto it_static = stc.simple_tensors.find(tensor);
        if (it_static != stc.simple_tensors.end()) {
            ggml_backend_meta_buffer_make_simple_tensors(tensor, [&](size_t j) { return stc.ctxs[j].get(); }, it_static->second);
            return GGML_STATUS_SUCCESS;
        }
    }
    ggml_backend_meta_simple_tensor_entry & entry = buf_ctx->initialized[tensor];
    if (entry.ctx) {
        ggml_reset(entry.ctx.get()); // the tensor that had this address is gone
    } else {
        const ggml_init_params params = {
            /*.mem_size   =*/ buf_ctx->bufs.size()*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        entry.ctx.reset(ggml_init(params));
    }
    ggml_backend_meta_buffer_make_simple_tensors(tensor, [&](size_t) { return entry.ctx.get(); }, entry.simple_tensors);
    return GGML_STATUS_SUCCESS;
}

// Translate canonical rows to the two packed banks without staging whole experts.
template <typename copy_t>
static void meta_expert_bank_ranges(const ggml_tensor * t, size_t offset, size_t size, const copy_t & copy) {
    const size_t end = offset + size;
    const size_t plane = t->nb[2];
    const size_t pitch = t->nb[1];
    const size_t base = ggml_nbytes(t)/9*2;
    auto strip = [&](size_t rank, size_t src, size_t dst, size_t width, size_t rows) {
        if (end <= src || offset >= src + (rows - 1)*pitch + width) {
            return;
        }
        auto edge = [&](size_t i) {
            const size_t s = src + i*pitch;
            const size_t lo = std::max(s, offset), hi = std::min(s + width, end);
            if (lo < hi) {
                copy(rank, dst + i*width + lo - s, lo - offset, hi - lo, 1, width, pitch);
            }
        };
        if (rows == 1) {
            edge(0);
            return;
        }
        size_t first = offset <= src ? 0 : (offset - src)/pitch;
        size_t last = std::min(rows, (end - src + pitch - 1)/pitch);
        if (first < last && offset > src + first*pitch) {
            edge(first++);
        }
        if (first < last && end < src + (last - 1)*pitch + width) {
            edge(--last);
        }
        if (first < last) {
            copy(rank, dst + first*width, src + first*pitch - offset, width, last - first, width, pitch);
        }
    };
    for (size_t e = offset/plane; e*plane < end; ++e) {
        const size_t owner = e % 4, slot = e/4;
        if (meta_expert_width_axis(t) == 0) {
            const size_t unit = pitch/9;
            const size_t rows = t->ne[1];
            for (size_t rank = 0; rank < 4; ++rank) {
                strip(rank, e*plane + 2*rank*unit, e*rows*2*unit, 2*unit, rows);
            }
            strip(owner, e*plane + 8*unit, base + slot*rows*unit, unit, rows);
        } else {
            const size_t unit = 256*pitch;
            for (size_t half = 0; half < 2; ++half) {
                for (size_t rank = 0; rank < 4; ++rank) {
                    strip(rank, e*plane + (half*9 + 2*rank)*unit, (e*4 + half*2)*unit, 2*unit, 1);
                }
                strip(owner, e*plane + (half*9 + 8)*unit, base + (slot*2 + half)*unit, unit, 1);
            }
        }
    }
}

// Split outer axes are contiguous byte intervals. Checkpoint transfers may start
// or end inside an interval, including inside a quantized block's stored bytes.
template <typename copy_t>
static bool ggml_backend_meta_outer_ranges(const ggml_tensor * tensor, const ggml_backend_meta_split_state & split,
        size_t n_devices, size_t offset, size_t size, const copy_t & copy) {
    if (split.axis < 0 || split.axis >= GGML_MAX_DIMS || (meta_expert_banks(tensor) && tensor->op == GGML_OP_NONE)) { return false; }
    for (int axis = split.axis + 1; axis < GGML_MAX_DIMS; ++axis) { if (tensor->ne[axis] != 1) { return false; } }
    GGML_ASSERT(offset <= ggml_nbytes(tensor) && size <= ggml_nbytes(tensor) - offset);
    if (!ggml_is_contiguous(tensor)) {
        if (split.n_segments != 1 || split.nr[0] != 1 || split.axis == 0) { return false; }
        ggml_tensor plane = *tensor;
        plane.ne[split.axis] = 1;
        const size_t stride = tensor->nb[split.axis], plane_bytes = ggml_nbytes(&plane);
        if (plane_bytes > stride) { return false; }
        size_t global = 0;
        for (size_t j = 0; j < n_devices; ++j) {
            const size_t count = split.ne[j];
            const size_t bytes = count ? (count - 1)*stride + plane_bytes : 0;
            const size_t begin = std::max(global, offset), end = std::min(global + bytes, offset + size);
            if (end > begin) { copy(j, begin - global, begin - offset, end - begin); }
            global += count*stride;
        }
        return true;
    }
    size_t global = 0;
    size_t local[GGML_BACKEND_META_MAX_DEVICES] = {};
    const int64_t block = split.axis == 0 ? ggml_blck_size(tensor->type) : 1;
    // A contiguous single-plane view can retain its larger parent's unused outer stride.
    const size_t stride = split.axis > 0 && tensor->ne[split.axis] == 1 ? ggml_nbytes(tensor) : tensor->nb[split.axis];
    for (size_t s = 0; s < split.n_segments; ++s) {
        for (size_t r = 0; r < split.nr[s]; ++r) {
            for (size_t j = 0; j < n_devices; ++j) {
                GGML_ASSERT(split.ne[s*n_devices + j] % block == 0);
                const size_t bytes = split.ne[s*n_devices + j]/block*stride;
                const size_t begin = std::max(global, offset);
                const size_t end = std::min(global + bytes, offset + size);
                if (end > begin) { copy(j, local[j] + begin - global, begin - offset, end - begin); }
                local[j] += bytes;
                global += bytes;
            }
        }
    }
    GGML_ASSERT(global == ggml_nbytes(tensor));
    return true;
}

static void ggml_backend_meta_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    if (meta_expert_banks(tensor) && tensor->op == GGML_OP_NONE) {
        meta_expert_bank_ranges(tensor, offset, size, [&](size_t rank, size_t local, size_t, size_t bytes, size_t rows, size_t, size_t) {
            ggml_backend_tensor_memset(ggml_backend_meta_buffer_simple_tensor(tensor, rank), value, local, rows*bytes);
        });
        return;
    }
    const ggml_backend_meta_split_state split_state =
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (ggml_backend_meta_outer_ranges(tensor, split_state, n_bufs, offset, size,
            [&](size_t rank, size_t local, size_t, size_t bytes) {
                ggml_backend_tensor_memset(ggml_backend_meta_buffer_simple_tensor(tensor, rank), value, local, bytes);
            })) { return; }
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        for (int64_t row = 0; row < row_count; row++) {
                            ggml_backend_tensor_memset(simple_tensor, value,
                                    simple_offsets[j] + (row_start + row)*simple_tensor->nb[1], nbytes);
                        }
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    for (int64_t row = 0; row < row_count; row++) {
                        ggml_backend_tensor_memset(simple_tensor, value,
                                simple_offsets[j] + (row_start + row)*simple_tensor->nb[2], nbytes);
                    }
                    simple_offsets[j] += nbytes;
                }
            }
        }
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2:
        case GGML_BACKEND_SPLIT_AXIS_3: {
            const size_t chunk_size_full = split_state.axis == GGML_BACKEND_SPLIT_AXIS_3 ? ggml_nbytes(tensor) : tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        / chunk_size_full;
            const int64_t i_stop  = (offset + size) / chunk_size_full;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size = split_state.axis == GGML_BACKEND_SPLIT_AXIS_3 ? ggml_nbytes(simple_tensor) : simple_tensor->nb[split_state.axis + 1];
                if (chunk_size == 0) {
                    continue;
                }
                for (int64_t i = i_start; i < i_stop; i++) {
                    ggml_backend_tensor_memset(simple_tensor, value, i*chunk_size, chunk_size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(value == 0);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (meta_expert_banks(tensor) && tensor->op == GGML_OP_NONE) {
        meta_expert_bank_ranges(tensor, offset, size, [&](size_t rank, size_t local, size_t src, size_t bytes, size_t rows, size_t dst_pitch, size_t src_pitch) {
            ggml_backend_tensor_set_2d(ggml_backend_meta_buffer_simple_tensor(tensor, rank),
                (const char *) data + src, local, bytes, rows, dst_pitch, src_pitch);
        });
        return;
    }
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (ggml_backend_meta_outer_ranges(tensor, split_state, n_bufs, offset, size,
            [&](size_t rank, size_t local, size_t src, size_t bytes) {
                ggml_backend_tensor_set(ggml_backend_meta_buffer_simple_tensor(tensor, rank), (const char *) data + src, local, bytes);
            })) { return; }
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2:
        case GGML_BACKEND_SPLIT_AXIS_3: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = split_state.axis == GGML_BACKEND_SPLIT_AXIS_3 ? ggml_nbytes(tensor) : tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = split_state.axis == GGML_BACKEND_SPLIT_AXIS_3 ? ggml_nbytes(simple_tensor) : simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_set(simple_tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                ggml_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static bool ggml_backend_meta_dense_layout(const ggml_tensor * tensor) {
    if (ggml_blck_size(tensor->type) != 1) { return false; }
    int axes[] = {0, 1, 2, 3};
    std::sort(axes, axes + GGML_MAX_DIMS, [&](int a, int b) { return tensor->nb[a] < tensor->nb[b]; });
    size_t bytes = ggml_type_size(tensor->type);
    for (int axis : axes) {
        if (tensor->ne[axis] > 1 && tensor->nb[axis] != bytes) { return false; }
        bytes *= tensor->ne[axis];
    }
    return bytes == ggml_nbytes(tensor);
}

// A dense permutation keeps physical byte order, not logical axis order.
// Reassemble the rank chunks in that order, including partial byte ranges.
static bool ggml_backend_meta_get_dense(const ggml_tensor * tensor, const ggml_backend_meta_split_state & split,
        size_t n_bufs, void * data, size_t offset, size_t size) {
    if (split.axis < 0 || split.axis >= GGML_MAX_DIMS || split.n_segments != 1 || split.nr[0] != 1 ||
            !ggml_backend_meta_dense_layout(tensor)) { return false; }
    GGML_ASSERT(offset <= ggml_nbytes(tensor) && size <= ggml_nbytes(tensor) - offset);
    if (!size) { return true; }
    const bool single = tensor->ne[split.axis] == 1;
    const size_t chunk = single ? ggml_nbytes(tensor) : tensor->nb[split.axis]*tensor->ne[split.axis];
    std::vector<size_t> chunks(n_bufs);
    size_t total = 0;
    for (size_t rank = 0; rank < n_bufs; ++rank) {
        const ggml_tensor * simple = ggml_backend_meta_buffer_simple_tensor(tensor, rank);
        if (ggml_is_empty(simple)) { continue; }
        GGML_ASSERT(ggml_backend_meta_dense_layout(simple));
        chunks[rank] = single ? ggml_nbytes(simple) : simple->nb[split.axis]*simple->ne[split.axis];
        total += chunks[rank];
    }
    GGML_ASSERT(total == chunk && chunk > 0);
    size_t rank_start = 0;
    for (size_t rank = 0; rank < n_bufs; ++rank) {
        const size_t local_chunk = chunks[rank];
        if (!local_chunk) { continue; }
        const ggml_tensor * simple = ggml_backend_meta_buffer_simple_tensor(tensor, rank);
        if (offset % chunk == 0 && size % chunk == 0) {
            ggml_backend_tensor_get_2d(simple, (char *) data + rank_start, offset/chunk*local_chunk,
                    local_chunk, size/chunk, local_chunk, chunk);
        } else {
            for (size_t row = offset/chunk; row <= (offset + size - 1)/chunk; ++row) {
                const size_t start = row*chunk + rank_start;
                const size_t begin = std::max(offset, start), end = std::min(offset + size, start + local_chunk);
                if (end > begin) {
                    ggml_backend_tensor_get(simple, (char *) data + begin - offset,
                            row*local_chunk + begin - start, end - begin);
                }
            }
        }
        rank_start += local_chunk;
    }
    return true;
}

static void ggml_backend_meta_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (meta_expert_banks(tensor) && tensor->op == GGML_OP_NONE) {
        meta_expert_bank_ranges(tensor, offset, size, [&](size_t rank, size_t local, size_t src, size_t bytes, size_t rows, size_t dst_pitch, size_t src_pitch) {
            ggml_backend_tensor_get_2d(ggml_backend_meta_buffer_simple_tensor(tensor, rank),
                (char *) data + src, local, bytes, rows, dst_pitch, src_pitch);
        });
        return;
    }
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ true);
    if (ggml_backend_meta_outer_ranges(tensor, split_state, n_bufs, offset, size,
            [&](size_t rank, size_t local, size_t dst, size_t bytes) {
                ggml_backend_tensor_get(ggml_backend_meta_buffer_simple_tensor(tensor, rank), (char *) data + dst, local, bytes);
            })) { return; }
    if (ggml_backend_meta_get_dense(tensor, split_state, n_bufs, data, offset, size)) { return; }
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2:
        case GGML_BACKEND_SPLIT_AXIS_3: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = split_state.axis == GGML_BACKEND_SPLIT_AXIS_3 ? ggml_nbytes(tensor) : tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++){
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = split_state.axis == GGML_BACKEND_SPLIT_AXIS_3 ? ggml_nbytes(simple_tensor) : simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get(simple_tensor, data, offset, size);
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static bool ggml_backend_meta_matching_copy(const ggml_tensor * src, const ggml_tensor * dst) {
    if (meta_expert_banks(src) != meta_expert_banks(dst)) { return false; }
    if (!ggml_backend_buffer_is_meta(src->buffer) || !ggml_backend_buffer_is_meta(dst->buffer) ||
            ggml_backend_buffer_get_type(src->buffer) != ggml_backend_buffer_get_type(dst->buffer) ||
            !ggml_are_same_layout(src, dst) || !ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const size_t count = ggml_backend_meta_buffer_n_bufs(dst->buffer);
    if (ggml_backend_meta_buffer_n_bufs(src->buffer) != count) { return false; }
    const auto a = ggml_backend_meta_get_split_state(src, false);
    const auto b = ggml_backend_meta_get_split_state(dst, false);
    if (a.axis != b.axis) { return false; }
    if (a.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        if (a.axis < 0 || a.axis >= GGML_MAX_DIMS || a.n_segments != b.n_segments) { return false; }
        for (size_t s = 0; s < a.n_segments; ++s) {
            if (a.nr[s] != b.nr[s]) { return false; }
            for (size_t i = 0; i < count; ++i) {
                if (a.ne[s*count + i] != b.ne[s*count + i]) { return false; }
            }
        }
    }
    for (size_t i = 0; i < count; ++i) {
        if (!ggml_are_same_layout(ggml_backend_meta_buffer_simple_tensor(src, i),
                                 ggml_backend_meta_buffer_simple_tensor(dst, i))) {
            return false;
        }
    }
    return true;
}

static bool ggml_backend_meta_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (buffer != dst->buffer || !ggml_backend_meta_matching_copy(src, dst)) { return false; }
    for (size_t i = 0; i < ggml_backend_meta_buffer_n_bufs(buffer); ++i) {
        if (ggml_is_empty(ggml_backend_meta_buffer_simple_tensor(src, i))) { continue; }
        ggml_backend_tensor_copy(ggml_backend_meta_buffer_simple_tensor(src, i), ggml_backend_meta_buffer_simple_tensor(dst, i));
    }
    return true;
}

static void ggml_backend_meta_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    const size_t n_buffers = ggml_backend_meta_buffer_n_bufs(buffer);
    for (size_t i = 0; i < n_buffers; i++) {
        ggml_backend_buffer_clear(ggml_backend_meta_buffer_simple_buffer(buffer, i), value);
    }
}

static void ggml_backend_meta_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        ggml_backend_buffer_reset(ggml_backend_meta_buffer_simple_buffer(buffer, i));
    }
}

// Keep split scratch warm across saves and restores on the same thread, without storing buffer pointers.
static thread_local std::unique_ptr<uint8_t[]> ggml_backend_meta_tensor_n_scratch[GGML_BACKEND_META_MAX_DEVICES];

// Whole split rows are packed per child buffer before transfer. Other layouts keep the scalar path.
template <bool write>
static void ggml_backend_meta_buffer_tensor_n(ggml_tensor * const * tensors, std::conditional_t<write, const void *, void *> const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    static const bool legacy = ggml_env_switch("GGML_TENSOR_N_STAGE_LEGACY");
    constexpr size_t part_ranges = 16*1024;
    constexpr size_t part_bytes  = 4*1024*1024;

    struct piece {
        uintptr_t host;
        size_t    start, width, rows, stride;
    };
    struct batch {
        ggml_backend_buffer_t      buffer;
        std::vector<ggml_tensor *> tensors;
        std::vector<size_t>        offsets;
        std::vector<size_t>        sizes;
        std::vector<uintptr_t>     host;
        std::unique_ptr<uint8_t[]> scratch;
        std::vector<piece>         pieces;
        size_t                     bytes = 0;
        size_t                     used = 0;

        void add(ggml_tensor * tensor, size_t offset, size_t size, uintptr_t ptr) {
            tensors.push_back(tensor);
            offsets.push_back(offset);
            sizes.push_back(size);
            host.push_back(ptr);
            bytes += size;
        }

        void flush(std::vector<size_t> & data_offsets) {
            if (tensors.empty()) {
                return;
            }
            const uintptr_t base = *std::min_element(host.begin(), host.end());
            data_offsets.resize(host.size());
            for (size_t i = 0; i < host.size(); ++i) {
                data_offsets[i] = host[i] - base;
            }
            if constexpr (write) {
                if (used && !buffer->iface.set_tensor_n && buffer->iface.set_tensor_2d) {
                    for (size_t i = 0; i < host.size(); ++i) {
                        ggml_backend_tensor_set(tensors[i], (const void *) host[i], offsets[i], sizes[i]);
                    }
                } else {
                    ggml_backend_tensor_set_n(tensors.data(), (const void *) base, offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
                }
            } else {
                if (used && !buffer->iface.get_tensor_n && buffer->iface.get_tensor_2d) {
                    for (size_t i = 0; i < host.size(); ++i) {
                        ggml_backend_tensor_get(tensors[i], (void *) host[i], offsets[i], sizes[i]);
                    }
                } else {
                    ggml_backend_tensor_get_n(tensors.data(), (void *) base, offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
                }
                for (const auto & c : pieces) {
                    for (size_t r = 0; r < c.rows; ++r) {
                        memcpy((void *) (c.host + r*c.stride), scratch.get() + c.start + r*c.width, c.width);
                    }
                }
            }
            tensors.clear();
            offsets.clear();
            sizes.clear();
            host.clear();
            pieces.clear();
            bytes = used = 0;
        }
    };
    std::vector<batch> batches;
    std::vector<size_t> data_offsets;
    struct plan {
        std::vector<batch> & batches;
        std::vector<size_t> & data_offsets;
        uintptr_t host;

        batch & of(ggml_tensor * tensor) {
            const auto buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
            for (auto & b : batches) {
                if (b.buffer == buffer) {
                    return b;
                }
            }
            batches.emplace_back();
            batches.back().buffer = buffer;
            return batches.back();
        }
    };

    const auto flush_all = [&]() {
        for (auto & b : batches) {
            b.flush(data_offsets);
        }
    };
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        plan p = { batches, data_offsets, (uintptr_t) data[i] };
        if (!legacy && ggml_backend_meta_tensor_ranges(tensors[i], offsets[i], sizes[i], /*read =*/ !write,
                [](ggml_tensor * tensor, size_t offset, size_t size, size_t data_offset, void * userdata) {
                    auto & p = *static_cast<plan *>(userdata);
                    batch & b = p.of(tensor);
                    if (b.used || b.tensors.size() == part_ranges || size > part_bytes - b.bytes) {
                        b.flush(p.data_offsets);
                    }
                    b.add(tensor, offset, size, p.host + data_offset);
                    if (size > part_bytes) {
                        b.flush(p.data_offsets);
                    }
                }, &p)) {
            continue;
        }
        if (!legacy && ggml_backend_meta_read_rows(tensors[i], offsets[i], sizes[i],
                [](ggml_tensor * tensor, size_t offset, size_t width, size_t rows, size_t pitch, size_t stride, size_t host, void * userdata) {
                    auto & p = *static_cast<plan *>(userdata);
                    batch & b = p.of(tensor);
                    const uintptr_t src = p.host + host;
                    if (b.bytes != b.used || width > part_bytes) {
                        b.flush(p.data_offsets);
                    }
                    if (width > part_bytes) {
                        for (size_t r = 0; r < rows; ++r) {
                            b.add(tensor, offset + r*pitch, width, src + r*stride);
                            b.flush(p.data_offsets);
                        }
                        return;
                    }
                    if (!b.scratch) {
                        const size_t slot = &b - p.batches.data();
                        if (slot < GGML_BACKEND_META_MAX_DEVICES) {
                            // Borrow the scratch so a nested copy cannot use the same storage.
                            b.scratch = std::move(ggml_backend_meta_tensor_n_scratch[slot]);
                        }
                        if (!b.scratch) {
                            b.scratch.reset(new uint8_t[part_bytes]);
                        }
                    }
                    for (size_t r = 0; r < rows;) {
                        const size_t ranges = part_ranges - b.tensors.size();
                        const size_t n = ranges ? std::min({ rows - r, (part_bytes - b.used)/width,
                                pitch == width ? rows - r : ranges }) : 0;
                        if (n == 0) {
                            b.flush(p.data_offsets);
                            continue;
                        }
                        uint8_t * dst = b.scratch.get() + b.used;
                        if constexpr (write) {
                            for (size_t j = 0; j < n; ++j) {
                                memcpy(dst + j*width, (const void *) (src + (r + j)*stride), width);
                            }
                        } else {
                            b.pieces.push_back({ src + r*stride, b.used, width, n, stride });
                        }

                        if (pitch == width) {
                            b.add(tensor, offset + r*pitch, n*width, (uintptr_t) dst);
                        } else {
                            for (size_t j = 0; j < n; ++j) {
                                b.add(tensor, offset + (r + j)*pitch, width, (uintptr_t) (dst + j*width));
                            }
                        }
                        b.used += n*width;
                        r += n;
                    }
                }, &p)) {
            continue;
        }
        flush_all();
        if constexpr (write) {
            ggml_backend_tensor_set(tensors[i], data[i], offsets[i], sizes[i]);
        } else {
            ggml_backend_tensor_get(tensors[i], data[i], offsets[i], sizes[i]);
        }
    }
    flush_all();
    for (size_t i = 0; i < std::min<size_t>(batches.size(), GGML_BACKEND_META_MAX_DEVICES); ++i) {
        if (batches[i].scratch) {
            ggml_backend_meta_tensor_n_scratch[i] = std::move(batches[i].scratch);
        }
    }
}

static void ggml_backend_meta_buffer_set_tensor_n(ggml_backend_buffer_t buffer, ggml_tensor * const * tensors, const void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    GGML_UNUSED(buffer);
    ggml_backend_meta_buffer_tensor_n<true>(tensors, data, offsets, sizes, n_tensors);
}

static void ggml_backend_meta_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const ggml_tensor * const * tensors, void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    GGML_UNUSED(buffer);
    ggml_backend_meta_buffer_tensor_n<false>(const_cast<ggml_tensor * const *>(tensors), data, offsets, sizes, n_tensors);
}

static const ggml_backend_buffer_i ggml_backend_meta_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_meta_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_meta_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ ggml_backend_meta_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_meta_buffer_clear,
    /* .reset           = */ ggml_backend_meta_buffer_reset,
    /* .set_tensor_n    = */ ggml_backend_meta_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_meta_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ NULL,
};

bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == ggml_backend_meta_buffer_iface.free_buffer;
}

bool ggml_backend_meta_read_rows(ggml_tensor * tensor, size_t offset, size_t size, ggml_backend_meta_rows_fn fn, void * userdata) {
    GGML_ASSERT(tensor != nullptr && tensor->buffer != nullptr && fn != nullptr);
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) { return false; }
    const auto split = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    if (split.axis != GGML_BACKEND_SPLIT_AXIS_0 && split.axis != GGML_BACKEND_SPLIT_AXIS_1) { return false; }
    if (!ggml_is_contiguous(tensor) || ggml_is_empty(tensor)) { return false; }
    const int axis = split.axis;
    const size_t stride = tensor->nb[axis + 1];
    const size_t packed = ggml_row_size(tensor->type, tensor->ne[0])*(axis == 0 ? 1 : tensor->ne[1]);
    if (stride != packed || offset % stride || size % stride) { return false; }
    for (size_t j = 0; j < n_bufs; ++j) {
        const ggml_tensor * child = ggml_backend_meta_buffer_simple_tensor(tensor, j);
        if (!ggml_is_empty(child) && !ggml_is_contiguous(child)) { return false; }
    }
    GGML_ASSERT(offset <= ggml_nbytes(tensor) && size <= ggml_nbytes(tensor) - offset);
    if (!size) { return true; }
    const size_t block = axis == 0 ? ggml_blck_size(tensor->type) : 1;
    size_t local[GGML_BACKEND_META_MAX_DEVICES] = {};
    size_t host = 0;
    for (size_t s = 0; s < split.n_segments; ++s) {
        for (size_t r = 0; r < split.nr[s]; ++r) {
            for (size_t j = 0; j < n_bufs; ++j) {
                GGML_ASSERT(split.ne[s*n_bufs + j] % block == 0);
                const size_t width = split.ne[s*n_bufs + j]/block*tensor->nb[axis];
                if (width == 0) { continue; }
                ggml_tensor * child = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t pitch = ggml_row_size(child->type, child->ne[0])*(axis == 0 ? 1 : child->ne[1]);
                fn(child, offset/stride*pitch + local[j], width, size/stride, pitch, stride, host, userdata);
                local[j] += width;
                host += width;
            }
        }
    }
    GGML_ASSERT(host == stride);
    return true;
}

bool ggml_backend_meta_tensor_ranges(ggml_tensor * tensor, size_t offset, size_t size, bool read, ggml_backend_meta_range_fn fn, void * userdata) {
    GGML_ASSERT(tensor != nullptr && tensor->buffer != nullptr && fn != nullptr);
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        fn(tensor, offset, size, 0, userdata);
        return true;
    }
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    // the split state cache has no lock: it is read here, not by the thread that copies
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (ggml_backend_meta_outer_ranges(tensor, split_state, n_bufs, offset, size,
            [&](size_t rank, size_t local, size_t src, size_t bytes) {
                fn(ggml_backend_meta_buffer_simple_tensor(tensor, rank), local, bytes, src, userdata);
            })) { return true; }
    if (split_state.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        return false;
    }
    for (size_t j = 0; j < (read ? 1 : n_bufs); j++) {
        fn(ggml_backend_meta_buffer_simple_tensor(tensor, j), offset, size, 0, userdata);
    }
    return true;
}

void ggml_backend_meta_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        if (buf_ctx->bufs[i]) {
            ggml_backend_buffer_set_usage(buf_ctx->bufs[i].get(), usage);
        }
    }
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    ggml_backend_meta_simple_tensor_container stc_static;

    size_t max_size = 0;
    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve(n_simple_bufts);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(buft, i), size);
        if (buf == nullptr) {
            // a device with no room: nothing is kept and the caller sees the failure a simple buffer type gives it (a
            // graph allocator fails its reserve, and a context gives retained graphs back before it tries again)
            for (ggml_backend_buffer_t made : bufs) {
                ggml_backend_buffer_free(made);
            }
            return nullptr;
        }
        bufs.push_back(buf);
        max_size = std::max(max_size, ggml_backend_buffer_get_size(buf));
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, bufs);

    return ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, buf_ctx, max_size);
}

ggml_backend_buffer_t ggml_backend_meta_buffer_alias(ggml_backend_buffer_t buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buf));
    const ggml_backend_meta_buffer_context * base = (const ggml_backend_meta_buffer_context *) buf->context;
    GGML_ASSERT(base->stc_static.simple_tensors.empty()); // allocated by its type: no tensors were allocated with it

    ggml_backend_meta_simple_tensor_container stc_static;
    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve(base->bufs.size());
    for (const ggml_backend_buffer_ptr & simple : base->bufs) {
        bufs.push_back(simple.get());
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, bufs);
    buf_ctx->alias = true;

    ggml_backend_buffer_t alias = ggml_backend_buffer_init(buf->buft, ggml_backend_meta_buffer_iface, buf_ctx, buf->size);
    alias->usage = buf->usage;
    return alias;
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    const ggml_init_params params_static = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static(params_static, n_simple_bufts);

    std::vector<ggml_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    ggml_backend_meta_buffer_context * meta_buf_ctx = new ggml_backend_meta_buffer_context(stc_static, bufs);

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, meta_buf_ctx, 0);
    ggml_backend_meta_simple_tensor_container & stc = meta_buf_ctx->stc_static;
    stc.simple_tensors.reserve(n_tensors);
    meta_buf_ctx->permanent_splits.reserve(n_tensors);
    bool all_leaves = true;
    for (int i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensors[i];
        t->buffer = meta_buf;
        ggml_backend_meta_buffer_make_simple_tensors(t, [&](size_t j) { return stc.ctxs[j].get(); }, stc.simple_tensors[t]);
        if (t->op == GGML_OP_NONE && (!t->view_src || meta_buf_ctx->permanent_splits.count(t->view_src))) {
            // A storage leaf, including a segment of another fixed leaf, has the same split for every graph.
            const auto * split = meta_buf_ctx->split_state_cache.find(t, true);
            GGML_ASSERT(split != nullptr);
            meta_buf_ctx->permanent_splits.emplace(t, *split);
            meta_buf_ctx->split_state_cache.erase(t, true);
        } else {
            all_leaves = false;
        }
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    if (all_leaves) {
        meta_buf_ctx->split_state_cache.reset_storage();
    }
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_context * ctx = meta_buf_ctx->stc_static.ctxs[i].get();
        ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, i);

        // If a ggml_context only has zero-sized tensors, ggml_backend_alloc_ctx_tensors_from_buft returns NULL.
        // For those edge cases, allocate a dummy buffer instead.
        bool any_nonzero_slice = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_nelements(t) != 0) {
                any_nonzero_slice = true;
                break;
            }
        }
        if (any_nonzero_slice) {
            meta_buf_ctx->bufs[i].reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, simple_buft));
        } else {
            meta_buf_ctx->bufs[i].reset(ggml_backend_buft_alloc_buffer(simple_buft, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = meta_buf_ctx->bufs[i].get();
            }
        }
        GGML_ASSERT(meta_buf_ctx->bufs[i]);
        meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));
    }
    return meta_buf;
}

//
// meta backend
//

static ggml_guid_t ggml_backend_meta_guid() {
    static ggml_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

struct ggml_backend_meta_context {
    struct cgraph_config {
        ggml_cgraph * cgraph_main = nullptr;
        int           offset      = 0; // Node offset vs. original graph

        std::vector<ggml_cgraph *> cgraphs_aux;
    };
    struct backend_config {
        ggml_backend_t backend;

        std::vector<cgraph_config>           cgraphs;
        std::vector<ggml_tensor *>           nodes;
        std::vector<ggml_backend_buffer_ptr> bufs;
        std::vector<ggml_backend_buffer_ptr> gather_bufs; // the other devices' tensors, for the generic gather

        backend_config(ggml_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };
    std::string                 name;
    std::vector<backend_config> backend_configs;
    ggml_context_ptr            ctx;
    std::vector<ggml_cgraph *>  cgraphs_aux;
    std::vector<ggml_tensor *>  nodes_aux;
    size_t                      n_reduce_steps;
    size_t                      max_tmp_size  = 0;
    size_t                      max_subgraphs = 0;
    size_t                      n_subgraphs   = 0;
    uint64_t                    uid           = 0;
    const bool                  trace_graphs  = ggml_env_switch("GGML_GRAPH_TRACE");

    void *                               comm_ctx       = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce = nullptr;
    ggml_backend_comm_allreduce_next_t   comm_allreduce_next = nullptr;
    ggml_backend_comm_allgather_tensor_t comm_allgather = nullptr; // null: the generic gather
    ggml_backend_comm_reduce_owned_tensor_t comm_reduce_owned = nullptr; // null: every reduction goes to every device
    ggml_backend_comm_allreduce_tensor_t comm_reduce_owned_rows = nullptr;
    enum class collective { none, reduce, gather };
    std::vector<collective>              collectives;
    // A subgraph's reduction whose only reader is a scatter by rows: the elements each device reads of it, else !valid
    struct owned_layout {
        bool    valid = false;
        bool    rows = false;
        int64_t begin[GGML_BACKEND_META_MAX_DEVICES] = {};
        int64_t len[GGML_BACKEND_META_MAX_DEVICES]   = {};
    };
    std::vector<owned_layout>            owned;
    ggml_backend_graph_next_t            graph_next     = nullptr; // the simple backends' look ahead, or null

    // The steps of the cgraphs evaluated before the one in use, by uid: each device's nodes and subgraphs, the gathers
    // and the reductions' layouts, which a change of cgraph otherwise makes again on the host. A context that evaluates
    // its retained graphs in turn pays that at every change: the graph of a depth probe every eighth round and the round
    // after it, a reply pass after a prompt pass (3.6 ms a change of a 5,900-node graph on four cards, Nov 11, 2026 box
    // log). As many as the captures kept (GGML_META_CAPTURE_GRAPHS), the one used least recently dropped first; a cgraph
    // without a uid has none. GGML_META_STEPS_KEEP_LEGACY=1: none are kept, and every change makes its steps again.
    struct kept_steps {
        uint64_t                                t_used      = 0;
        int                                     n_nodes     = 0;
        size_t                                  n_subgraphs = 0;
        std::vector<std::vector<cgraph_config>> cgraphs; // a device
        std::vector<std::vector<ggml_tensor *>> nodes;   // a device
        std::vector<collective>                 collectives;
        std::vector<owned_layout>               owned;
        ggml_context_ptr                        ctx;
    };
    const bool                               steps_keep  = !ggml_env_switch("GGML_META_STEPS_KEEP_LEGACY");
    std::unordered_map<uint64_t, kept_steps> steps_kept;
    uint64_t                                 steps_clock = 0;
    ggml_context_ptr                         ctx_steps;       // the subgraphs' cgraphs of the steps in use
    int                                      n_nodes     = 0; // of the cgraph whose steps are in use

    // A whole evaluation of a cgraph, every step's subgraph and all-reduce on every device, captured into one graph a
    // device and replayed with one launch a device while the cgraph's uid holds (ggml_backend_meta_graph_compute): the
    // simple backends' capture functions (ggml-backend.h), null where they have none, and the state of the cgraphs
    // evaluated last. A llama.cpp context computes its last graph and up to 3 graph slots in turn, each keeping its uid.
    struct capture_state {
        ggml_backend_comm_allreduce_capturable_t allreduce_capturable = nullptr;
        ggml_backend_comm_allgather_capturable_t allgather_capturable = nullptr; // null: no gather is captured
        ggml_backend_graph_capturable_t          graph_capturable     = nullptr;
        ggml_backend_capture_begin_t             begin                = nullptr;
        ggml_backend_capture_end_t               end                  = nullptr;
        ggml_backend_capture_end_ranked_t        end_ranked           = nullptr;
        ggml_backend_capture_no_memory_t         no_memory            = nullptr; // null: a capture is never put off
        ggml_backend_capture_launch_t            launch               = nullptr;
        ggml_backend_capture_free_t              free                 = nullptr;
        ggml_backend_capture_epoch_t             epoch                = nullptr; // null: backend never invalidates captures

        struct graph {
            uint64_t            uid     = 0;     // the cgraph
            uint64_t            parent  = 0;     // its scheduler graph generation
            int                 n_nodes = 0;
            int                 n_evals = 0;     // its evaluations so far
            bool                refused = false; // it cannot be captured
            std::vector<void *> execs;           // its graphs, one a device, once captured
        };
        struct generation {
            uint64_t              t_used = 0; // the evaluation it was last used by
            std::vector<uint64_t> fragments;
        };
        // scheduler graphs kept, not individual splits: 4, or GGML_META_CAPTURE_GRAPHS (a context that retains a graph
        // for each count of sequences, LLAMA_GRAPH_ANY_SEQS with LLAMA_GRAPH_SLOTS, needs one for each of them)
        const size_t n_graphs_max = (size_t) ggml_env_int("GGML_META_CAPTURE_GRAPHS");
        std::unordered_map<uint64_t, graph>      graphs;
        std::unordered_map<uint64_t, generation> generations;
        std::vector<uint64_t>                    epochs;
        uint64_t                                 t_now = 0; // the evaluations so far, t_used's clock

        bool available() const {
            return allreduce_capturable != nullptr && graph_capturable != nullptr && begin != nullptr && end != nullptr &&
                launch != nullptr && free != nullptr;
        }
    } capture;

    void capture_free(capture_state::graph & g) {
        for (size_t j = 0; j < g.execs.size(); j++) {
            capture.free(backend_configs[j].backend, g.execs[j]);
        }
        g.execs.clear();
    }

    // Drop retained captures whenever any backend freed pooled device scratch.
    bool capture_sync_epochs() {
        if (capture.epoch == nullptr) {
            return false;
        }
        const size_t n = backend_configs.size();
        if (capture.epochs.size() != n) {
            capture.epochs.resize(n);
            for (size_t j = 0; j < n; j++) {
                capture.epochs[j] = capture.epoch(backend_configs[j].backend);
            }
            return false;
        }
        bool changed = false;
        for (size_t j = 0; j < n; j++) {
            const uint64_t cur = capture.epoch(backend_configs[j].backend);
            if (cur != capture.epochs[j]) {
                capture.epochs[j] = cur;
                changed = true;
            }
        }
        if (changed) {
            if (!capture.graphs.empty()) {
            }
            for (auto & entry : capture.graphs) {
                capture_free(entry.second);
            }
            capture.graphs.clear();
            capture.generations.clear();
        }
        return changed;
    }

    // the state of the cgraph of this uid, new if it has none
    capture_state::graph & capture_graph(uint64_t uid, int n_nodes, uint64_t parent) {
        parent = parent ? parent : uid;
        capture.t_now++;

        auto fragment = capture.graphs.find(uid);
        if (fragment != capture.graphs.end()) {
            GGML_ASSERT(fragment->second.parent == parent);
            auto generation = capture.generations.find(parent);
            GGML_ASSERT(generation != capture.generations.end());
            generation->second.t_used = capture.t_now;
            return fragment->second;
        }

        auto generation = capture.generations.find(parent);
        if (generation == capture.generations.end()) {
            if (capture.generations.size() >= capture.n_graphs_max) {
                auto lru = capture.generations.begin();
                for (auto it = capture.generations.begin(); it != capture.generations.end(); ++it) {
                    if (it->second.t_used < lru->second.t_used) {
                        lru = it;
                    }
                }
                for (uint64_t retired_uid : lru->second.fragments) {
                    auto retired = capture.graphs.find(retired_uid);
                    GGML_ASSERT(retired != capture.graphs.end());
                    if (trace_graphs) {
                        GGML_LOG_INFO("graph_trace layer=meta event=evict context=%p uid=%llu reason=lru next_uid=%llu nodes=%d executables=%zu\n",
                            (void *) this, (unsigned long long) retired->second.uid, (unsigned long long) uid,
                            retired->second.n_nodes, retired->second.execs.size());
                    }
                    capture_free(retired->second);
                    capture.graphs.erase(retired);
                }
                capture.generations.erase(lru);
            }
            generation = capture.generations.emplace(parent, capture_state::generation{}).first;
        }

        generation->second.t_used = capture.t_now;
        fragment = capture.graphs.emplace(uid, capture_state::graph{}).first;
        fragment->second.uid     = uid;
        fragment->second.parent  = parent;
        fragment->second.n_nodes = n_nodes;
        generation->second.fragments.push_back(uid);
        if (trace_graphs) {
            GGML_LOG_INFO("graph_trace layer=meta event=miss context=%p uid=%llu nodes=%d entries=%zu\n",
                (void *) this, (unsigned long long) uid, n_nodes, capture.graphs.size());
        }
        return fragment->second;
    }

    // Sets the steps in use aside for their cgraph's next evaluation, and leaves none in use.
    void steps_put() {
        if (uid != 0 && steps_keep) {
            if (steps_kept.size() >= capture.n_graphs_max) {
                auto lru = steps_kept.begin();
                for (auto it = steps_kept.begin(); it != steps_kept.end(); ++it) {
                    if (it->second.t_used < lru->second.t_used) {
                        lru = it;
                    }
                }
                steps_kept.erase(lru);
            }
            kept_steps & kept = steps_kept[uid];
            kept.t_used      = ++steps_clock;
            kept.n_nodes     = n_nodes;
            kept.n_subgraphs = n_subgraphs;
            kept.cgraphs.resize(backend_configs.size());
            kept.nodes.resize(backend_configs.size());
            for (size_t j = 0; j < backend_configs.size(); j++) {
                kept.cgraphs[j] = std::move(backend_configs[j].cgraphs);
                kept.nodes[j]   = std::move(backend_configs[j].nodes);
            }
            kept.collectives = std::move(collectives);
            kept.owned   = std::move(owned);
            kept.ctx     = std::move(ctx_steps);
        }
        for (auto & bcj : backend_configs) {
            bcj.cgraphs.clear();
            bcj.nodes.clear();
        }
        collectives.clear();
        owned.clear();
        ctx_steps.reset();
        uid         = 0;
        n_nodes     = 0;
        n_subgraphs = 0;
    }

    // Takes the steps kept for a cgraph back into use. False when none are kept for it.
    bool steps_take(uint64_t uid_cgraph, int n_nodes_cgraph) {
        const auto it = uid_cgraph != 0 ? steps_kept.find(uid_cgraph) : steps_kept.end();
        if (it == steps_kept.end()) {
            return false;
        }
        kept_steps & kept = it->second;
        const bool same = kept.n_nodes == n_nodes_cgraph;
        if (same) {
            for (size_t j = 0; j < backend_configs.size(); j++) {
                backend_configs[j].cgraphs = std::move(kept.cgraphs[j]);
                backend_configs[j].nodes   = std::move(kept.nodes[j]);
            }
            collectives = std::move(kept.collectives);
            owned       = std::move(kept.owned);
            ctx_steps   = std::move(kept.ctx);
            uid         = uid_cgraph;
            n_nodes     = kept.n_nodes;
            n_subgraphs = kept.n_subgraphs;
        }
        steps_kept.erase(it);
        return same;
    }

    void retire_graph(uint64_t uid_cgraph, uint64_t uid_parent) {
        if (uid_cgraph != 0) {
            if (uid == uid_cgraph) {
                steps_put();
            }
            steps_kept.erase(uid_cgraph);
        }
        const uint64_t parent = uid_parent ? uid_parent : uid_cgraph;
        if (parent == 0) {
            return;
        }
        auto gen = capture.generations.find(parent);
        if (gen == capture.generations.end()) {
            return;
        }
        if (trace_graphs) {
            GGML_LOG_INFO("graph_trace layer=meta event=retire context=%p uid=%llu parent_uid=%llu fragments=%zu\n",
                (void *) this, (unsigned long long) uid_cgraph, (unsigned long long) parent, gen->second.fragments.size());
        }
        for (uint64_t retired_uid : gen->second.fragments) {
            if (uid == retired_uid) {
                steps_put();
            }
            steps_kept.erase(retired_uid);
            auto retired = capture.graphs.find(retired_uid);
            if (retired != capture.graphs.end()) {
                capture_free(retired->second);
                capture.graphs.erase(retired);
            }
        }
        capture.generations.erase(gen);
    }

    // Launches a replay on every device. The calling thread launches the devices in turn; at the start of each replay it
    // wakes a thread a device after the first, and that thread launches its device if the calling thread has not taken
    // it yet. A launch can block inside the call until its device drains (the graph's work does not fit the device's
    // launch queue), and a device drains only once its peers reach the graph's first all-reduce, so one thread launching
    // the devices in turn deadlocks (NCCL docs, "Using NCCL with CUDA Graphs"); here a device the blocked calling thread
    // has not reached is launched by its own thread. When no launch blocks, the calling thread has usually launched every
    // device before the threads wake, and a replay costs what launching in turn costs. launch_all returns once every
    // launch returned, so what the calling thread queues next follows the replay on every device.
    struct capture_launcher {
        ggml_backend_capture_launch_t              launch;
        std::vector<ggml_backend_t>                backends;
        std::vector<std::thread>                   threads;      // device j's is threads[j - 1]
        std::unique_ptr<std::atomic<uint64_t>[]>   claimed;      // the last replay device j was taken for
        std::atomic<int>                           n_taking{0};  // threads taking a device or launching it
        std::mutex                                 mtx;
        std::condition_variable                    cv_start;
        std::condition_variable                    cv_done;
        const std::vector<void *> *                execs     = nullptr; // the replay's graphs, one a device
        uint64_t                                   n_started = 0;       // replays started; replay g is numbered g
        bool                                       stop      = false;

        capture_launcher(ggml_backend_capture_launch_t launch_fn, std::vector<ggml_backend_t> device_backends) :
            launch(launch_fn), backends(std::move(device_backends)), claimed(new std::atomic<uint64_t>[backends.size()]) {
            for (size_t j = 0; j < backends.size(); j++) {
                claimed[j] = 0;
            }
            for (size_t j = 1; j < backends.size(); j++) {
                threads.emplace_back([this, j] { run(j); });
            }
        }

        ~capture_launcher() {
            {
                std::lock_guard<std::mutex> lock(mtx);
                stop = true;
            }
            cv_start.notify_all();
            for (std::thread & t : threads) {
                t.join();
            }
        }

        // device j for replay g, unless another thread took it
        bool take(size_t j, uint64_t g) {
            uint64_t prev = g - 1;
            return claimed[j].compare_exchange_strong(prev, g);
        }

        void run(size_t j) {
            uint64_t n_seen = 0;
            while (true) {
                uint64_t                    g;
                const std::vector<void *> * ex;
                {
                    std::unique_lock<std::mutex> lock(mtx);
                    cv_start.wait(lock, [&] { return stop || n_started != n_seen; });
                    if (stop) {
                        return;
                    }
                    n_seen = g = n_started;
                    ex         = execs;
                }
                // A thread can wake after launch_all(g) returned and the replayed graphs were freed, so it reads them only
                // once it took device j: then launch_all(g) has not returned, as it fails its own take of j or waits for
                // n_taking, raised before the take.
                n_taking++;
                if (take(j, g)) {
                    launch(backends[j], (*ex)[j]);
                }
                if (--n_taking == 0) {
                    std::lock_guard<std::mutex> lock(mtx);
                    cv_done.notify_one();
                }
            }
        }

        void launch_all(const std::vector<void *> & e) {
            uint64_t g;
            {
                std::lock_guard<std::mutex> lock(mtx);
                execs = &e;
                g = ++n_started;
            }
            cv_start.notify_all();
            for (size_t j = 0; j < backends.size(); j++) {
                if (take(j, g)) {
                    launch(backends[j], e[j]);
                }
            }
            // a thread still taking or launching: a launch takes microseconds, so yield a while before sleeping
            for (int i = 0; i < 1000 && n_taking.load() != 0; i++) {
                std::this_thread::yield();
            }
            if (n_taking.load() != 0) {
                std::unique_lock<std::mutex> lock(mtx);
                cv_done.wait(lock, [&] { return n_taking.load() == 0; });
            }
        }
    };
    std::unique_ptr<capture_launcher> launcher; // made at the first replay

    // launch a captured evaluation in parallel across devices
    void capture_launch(const capture_state::graph & g) {
        if (!launcher) {
            std::vector<ggml_backend_t> backends;
            for (const backend_config & bc : backend_configs) {
                backends.push_back(bc.backend);
            }
            launcher = std::make_unique<capture_launcher>(capture.launch, std::move(backends));
        }
        launcher->launch_all(g.execs);
    }

    // Runs a function for every device at once: the first device's on the calling thread, each other device's on a thread
    // of its own. An evaluation that is not replayed queues each device's kernels step by step, and from one thread the
    // devices wait on the host: a target decode of 5,897 nodes on four cards took 45 ms of queuing at 1 row and 79 ms at
    // 66, where its replay takes 13 and 48 (Nov 10, 2026 box trace). run_all returns once every call returned, so what
    // the calling thread queues next (the all-reduce) follows the step on every device. A thread waits for the next call
    // in a short spin, as the steps of one evaluation follow each other within microseconds, then sleeps.
    struct device_threads {
        using fn_t = std::function<void(size_t)>;
        std::vector<std::thread> threads;      // device j's is threads[j - 1]
        std::mutex               mtx;
        std::condition_variable  cv_start;
        std::condition_variable  cv_done;
        std::atomic<uint64_t>    n_started{0}; // calls started; each thread runs each of them once
        std::atomic<int>         n_left{0};    // threads whose call has not returned
        const fn_t *             fn        = nullptr;
        bool                     stop      = false;

        explicit device_threads(size_t n_devices) {
            for (size_t j = 1; j < n_devices; j++) {
                threads.emplace_back([this, j] { run(j); });
            }
        }

        ~device_threads() {
            {
                std::lock_guard<std::mutex> lock(mtx);
                stop = true;
            }
            cv_start.notify_all();
            for (std::thread & t : threads) {
                t.join();
            }
        }

        void run(size_t j) {
            uint64_t n_seen = 0;
            while (true) {
                for (int i = 0; i < 2000 && n_started.load() == n_seen; i++) {
                    std::this_thread::yield();
                }
                if (n_started.load() == n_seen) {
                    std::unique_lock<std::mutex> lock(mtx);
                    cv_start.wait(lock, [&] { return stop || n_started.load() != n_seen; });
                    if (n_started.load() == n_seen) {
                        return;
                    }
                }
                // run_all waits for every thread, so a thread misses no call: the next one is n_seen + 1, and fn was set
                // before n_started counted it
                n_seen++;
                (*fn)(j);
                if (n_left.fetch_sub(1) == 1) {
                    std::lock_guard<std::mutex> lock(mtx);
                    cv_done.notify_one();
                }
            }
        }

        void run_all(const fn_t & f) {
            {
                std::lock_guard<std::mutex> lock(mtx);
                fn = &f;
                n_left.store((int) threads.size());
                n_started.fetch_add(1);
            }
            cv_start.notify_all();
            f(0);
            for (int i = 0; i < 2000 && n_left.load() != 0; i++) {
                std::this_thread::yield();
            }
            if (n_left.load() != 0) {
                std::unique_lock<std::mutex> lock(mtx);
                cv_done.wait(lock, [&] { return n_left.load() == 0; });
            }
        }
    };
    std::unique_ptr<device_threads> step_threads; // made at the first evaluation that is not replayed

    // f(j) for every device j, each on its device's thread. Four RTX PRO 6000, 23 sessions, the reductions on the copy engines, so that no evaluation is
    // captured whole and every step queues its subgraphs, a quarter of them kernel by kernel (Nov 11, 2026): 36.3
    // and 37.2 tok/s a session against 31.9 and 31.6 in turn; the steps of under 69 rows 77 ms against 103, the
    // 69-row step 49.8 against 50.6. A rank on each of two cards (RTX 5080 and RTX 5070 Ti): the compute after a
    // build 18.8 to 20.3 ms against 23.0 to 23.2, the capturing evaluation 21.7 to 23.1 against 27.6 to 27.8, replays
    // of a whole evaluation as before. Two ranks on one card queue into one device context and gain nothing (23.2 ms
    // against 23.7, RTX 5070 Ti).
    void device_run(const device_threads::fn_t & f) {
        if (backend_configs.size() < 2) {
            for (size_t j = 0; j < backend_configs.size(); j++) {
                f(j);
            }
            return;
        }
        if (!step_threads) {
            step_threads = std::make_unique<device_threads>(backend_configs.size());
        }
        step_threads->run_all(f);
    }

    ggml_backend_meta_context(ggml_backend_dev_t meta_dev, const char * params) {
        const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = std::ceil(std::log2(n_devs));
        name = "Meta(";
        std::vector<ggml_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_dev_name(simple_dev);
            simple_backends.push_back(ggml_backend_dev_init(simple_dev, params));
            backend_configs.emplace_back(simple_backends.back(), n_reduce_steps);
        }
        name += ")";

        if (n_devs > 1) {
            ggml_backend_comm_init_t comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_init");
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
            }
        }
        if (comm_ctx != nullptr) {
            comm_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_tensor");
            GGML_ASSERT(comm_allreduce != nullptr);

            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0]));
            comm_allreduce_next = (ggml_backend_comm_allreduce_next_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_next");
            comm_allgather = (ggml_backend_comm_allgather_tensor_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allgather_tensor");
            comm_reduce_owned_rows = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_reduce_owned_rows");
            comm_reduce_owned = (ggml_backend_comm_reduce_owned_tensor_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_reduce_owned_tensor");
            capture.allreduce_capturable = (ggml_backend_comm_allreduce_capturable_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_capturable");
            capture.allgather_capturable = (ggml_backend_comm_allgather_capturable_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allgather_capturable");
            capture.graph_capturable = (ggml_backend_graph_capturable_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_graph_capturable");
            capture.begin  = (ggml_backend_capture_begin_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_capture_begin");
            capture.end    = (ggml_backend_capture_end_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_capture_end");
            capture.end_ranked = (ggml_backend_capture_end_ranked_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_capture_end_ranked");
            capture.no_memory = (ggml_backend_capture_no_memory_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_capture_no_memory");
            capture.launch = (ggml_backend_capture_launch_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_capture_launch");
            capture.free   = (ggml_backend_capture_free_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_capture_free");
            capture.epoch  = (ggml_backend_capture_epoch_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_capture_epoch");
            graph_next     = (ggml_backend_graph_next_t)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_graph_next");
        }
    }

    ~ggml_backend_meta_context() {
        launcher.reset();
        step_threads.reset();
        for (auto & entry : capture.graphs) {
            capture_free(entry.second);
        }
        if (comm_ctx != nullptr) {
            ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_configs[0].backend)), "ggml_backend_comm_free");
            GGML_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        for (auto & bc : backend_configs) {
            ggml_backend_free(bc.backend);
        }
    }
};

static const char * ggml_backend_meta_get_name(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void ggml_backend_meta_free(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    delete backend_ctx;
    delete backend;
}

static void ggml_backend_meta_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (meta_expert_banks(tensor) && tensor->op == GGML_OP_NONE) {
        meta_expert_bank_ranges(tensor, offset, size, [&](size_t rank, size_t local, size_t src, size_t bytes, size_t rows, size_t dst_pitch, size_t src_pitch) {
            ggml_backend_tensor_set_2d_async(ggml_backend_meta_simple_backend(backend, rank), ggml_backend_meta_buffer_simple_tensor(tensor, rank),
                (const char *) data + src, local, bytes, rows, dst_pitch, src_pitch);
        });
        return;
    }
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);

    // Incremental metadata patches use the same device intervals as checkpoint transfers.
    if (ggml_backend_meta_outer_ranges(tensor, split_state, n_backends, offset, size,
            [&](size_t rank, size_t local, size_t source, size_t bytes) {
                ggml_backend_tensor_set_async(ggml_backend_meta_simple_backend(backend, rank),
                    ggml_backend_meta_buffer_simple_tensor(tensor, rank), (const char *) data + source, local, bytes);
            })) { return; }

    // A copy of the caller's data goes to each device as it is (a mirror) or as one chunk (a split in one segment, set
    // whole). The rest (a partial sum's shares, made on the host; several segments; a split set from an offset) the
    // buffer's set writes synchronously, once the devices have finished the work queued before it.
    const bool mirrored = split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    const bool chunked  = (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1 ||
        split_state.axis == GGML_BACKEND_SPLIT_AXIS_2 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_3) && split_state.n_segments == 1 && split_state.nr[0] == 1 &&
        offset == 0 && ggml_is_contiguous(tensor) && size %
            (split_state.axis == GGML_BACKEND_SPLIT_AXIS_3 ? ggml_nbytes(tensor) : tensor->nb[split_state.axis + 1]) == 0;
    if (!mirrored && !chunked) {
        for (size_t j = 0; j < n_backends; j++) {
            ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, j));
        }
        ggml_backend_tensor_set(tensor, data, offset, size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2:
        case GGML_BACKEND_SPLIT_AXIS_3: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = split_state.axis == GGML_BACKEND_SPLIT_AXIS_3 ? ggml_nbytes(tensor) : tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = split_state.axis == GGML_BACKEND_SPLIT_AXIS_3 ? ggml_nbytes(simple_tensor) : simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_set_2d_async(simple_backend, simple_tensor, (const char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_tensor_set_async(
                    ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_set_tensor_2d_async(ggml_backend_t backend, ggml_tensor * tensor,
        const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    const auto split = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (split.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        for (size_t rank = 0; rank < ggml_backend_meta_n_backends(backend); ++rank) {
            ggml_backend_tensor_set_2d_async(ggml_backend_meta_simple_backend(backend, rank),
                    ggml_backend_meta_buffer_simple_tensor(tensor, rank), data, offset, size, n_copies, stride_tensor, stride_data);
        }
    } else {
        for (size_t i = 0; i < n_copies; ++i) {
            ggml_backend_meta_set_tensor_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
    }
}

static void ggml_backend_meta_set_tensor_n_async(ggml_backend_t backend, struct ggml_tensor * const * tensors,
        const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    struct rank_batch {
        std::vector<ggml_tensor *> tensors;
        std::vector<const void *>  data;
        std::vector<size_t>        offsets;
        std::vector<size_t>        sizes;

        void push(ggml_tensor * t, const void * d, size_t off, size_t sz) {
            tensors.push_back(t);
            data.push_back(d);
            offsets.push_back(off);
            sizes.push_back(sz);
        }

        void clear() {
            tensors.clear();
            data.clear();
            offsets.clear();
            sizes.clear();
        }
    };
    std::vector<rank_batch> per_rank(n_backends);
    bool has_pending = false;

    auto flush = [&]() {
        if (!has_pending) {
            return;
        }
        for (size_t rank = 0; rank < n_backends; rank++) {
            auto & b = per_rank[rank];
            if (b.tensors.empty()) {
                continue;
            }
            ggml_backend_tensor_set_n_async(
                ggml_backend_meta_simple_backend(backend, rank),
                b.tensors.data(), b.data.data(), b.offsets.data(), b.sizes.data(), b.tensors.size());
            b.clear();
        }
        has_pending = false;
    };

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        ggml_tensor * tensor = tensors[i];
        const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
        if (ggml_backend_meta_outer_ranges(tensor, split_state, n_backends, offsets[i], sizes[i],
                [&](size_t rank, size_t local, size_t source, size_t bytes) {
                    per_rank[rank].push(
                        ggml_backend_meta_buffer_simple_tensor(tensor, rank),
                        (const char *) data[i] + source, local, bytes);
                    has_pending = true;
                })) {
            continue;
        }
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            for (size_t rank = 0; rank < n_backends; rank++) {
                per_rank[rank].push(
                    ggml_backend_meta_buffer_simple_tensor(tensor, rank),
                    data[i], offsets[i], sizes[i]);
            }
            has_pending = true;
            continue;
        }
        flush();
        ggml_backend_meta_set_tensor_async(backend, tensor, data[i], offsets[i], sizes[i]);
    }
    flush();
}

static bool ggml_backend_meta_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst,
        const ggml_tensor * src, ggml_tensor * dst) {
    if (!backend_src || !backend_dst || !ggml_backend_is_meta(backend_src) || !ggml_backend_is_meta(backend_dst) ||
            !ggml_backend_meta_matching_copy(src, dst) ||
            ggml_backend_get_device(backend_src) != ggml_backend_buft_get_device(ggml_backend_buffer_get_type(src->buffer)) ||
            ggml_backend_get_device(backend_dst) != ggml_backend_buft_get_device(ggml_backend_buffer_get_type(dst->buffer))) {
        return false;
    }
    const size_t count = ggml_backend_meta_buffer_n_bufs(dst->buffer);
    if (ggml_backend_meta_n_backends(backend_src) != count || ggml_backend_meta_n_backends(backend_dst) != count) { return false; }
    for (size_t i = 0; i < count; ++i) {
        if (ggml_is_empty(ggml_backend_meta_buffer_simple_tensor(src, i))) { continue; }
        ggml_backend_tensor_copy_async(ggml_backend_meta_simple_backend(backend_src, i), ggml_backend_meta_simple_backend(backend_dst, i),
                ggml_backend_meta_buffer_simple_tensor(src, i), ggml_backend_meta_buffer_simple_tensor(dst, i));
    }
    return true;
}

static void ggml_backend_meta_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (meta_expert_banks(tensor) && tensor->op == GGML_OP_NONE) {
        meta_expert_bank_ranges(tensor, offset, size, [&](size_t rank, size_t local, size_t src, size_t bytes, size_t rows, size_t dst_pitch, size_t src_pitch) {
            ggml_backend_tensor_get_2d_async(ggml_backend_meta_simple_backend(backend, rank), ggml_backend_meta_buffer_simple_tensor(tensor, rank),
                (char *) data + src, local, bytes, rows, dst_pitch, src_pitch);
        });
        return;
    }
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    // Read post-sync split state so reduced terminal PARTIAL outputs map to MIRRORED.
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ true);
    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 && split_state.nr[0] != 0 &&
                tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
                offset % tensor->nb[1] == 0 && size % tensor->nb[1] == 0) {
            const int64_t row_start = offset / tensor->nb[1];
            const int64_t row_count = size   / tensor->nb[1];
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);
            const int64_t blck_size = ggml_blck_size(tensor->type);
            size_t offset_data = 0;
            std::vector<size_t> simple_offsets(n_backends, 0);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_backends; j++) {
                        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_backends + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_backends + j] / blck_size * tensor->nb[0];
                        if (nbytes > 0 && row_count > 0) {
                            ggml_backend_tensor_get_2d_async(ggml_backend_meta_simple_backend(backend, j), simple_tensor,
                                (char *) data + offset_data, simple_offsets[j] + row_start * simple_tensor->nb[1],
                                nbytes, row_count, simple_tensor->nb[1], tensor->nb[1]);
                        }
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data * row_count == size);
            return;
        }
        for (size_t j = 0; j < n_backends; j++) {
            ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, j));
        }
        ggml_backend_tensor_get(tensor, data, offset, size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2:
        case GGML_BACKEND_SPLIT_AXIS_3: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = split_state.axis == GGML_BACKEND_SPLIT_AXIS_3 ? ggml_nbytes(tensor) : tensor->nb[split_state.axis + 1];
            if (chunk_size_full == ggml_nbytes(tensor)) {
                // An outermost split is a concatenation of device ranges, including empty owners.
                size_t start = 0;
                for (size_t j = 0; j < n_backends; ++j) {
                    const auto * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t end = start + ggml_nbytes(simple_tensor);
                    const size_t first = std::max(start, offset);
                    const size_t last = std::min(end, offset + size);
                    if (first < last) {
                        ggml_backend_tensor_get_async(ggml_backend_meta_simple_backend(backend, j), simple_tensor,
                                (char *) data + first - offset, first - start, last - first);
                    }
                    start = end;
                }
                GGML_ASSERT(start == chunk_size_full);
                break;
            }
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = split_state.axis == GGML_BACKEND_SPLIT_AXIS_3 ? ggml_nbytes(simple_tensor) : simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_get_2d_async(simple_backend, simple_tensor, (char *) data + offset_j, simple_offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, 0);
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, i));
    }
}

// A materialized transpose followed by a channel scatter reads only an equal quarter of each original row per device,
// whatever tokens and sequences the rows are.
static bool ggml_backend_meta_owned_hidden_rows(const ggml_cgraph * graph, int i, size_t n_devices) {
    const ggml_tensor * root = graph->nodes[i];
    if (n_devices != 4 || root->type != GGML_TYPE_F32 || root->ne[0] != 4608 ||
            root->ne[2] != 1 || root->ne[3] != 1 || !ggml_is_contiguous(root) || root->view_src) {
        return false;
    }

    const ggml_op ops[] = {GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE};
    const ggml_tensor * chain[5] = {root};
    int curr = i;
    for (int k = 0; k < 4; ++k) {
        if ((chain[k]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(graph, curr) != 1) { return false; }
        do { ++curr; } while (curr < graph->n_nodes && graph->nodes[curr]->src[0] != chain[k]);
        if (curr == graph->n_nodes || graph->nodes[curr]->op != ops[k]) { return false; }
        chain[k + 1] = graph->nodes[curr];
    }
    const ggml_tensor * reshape = chain[1], * perm = chain[2], * cont = chain[3], * scatter = chain[4];
    if (reshape->view_src != root || reshape->view_offs || reshape->ne[0] != 4608 ||
            reshape->ne[1]*reshape->ne[2] != root->ne[1] || reshape->ne[3] != 1 || !ggml_is_contiguous(reshape) ||
            perm->view_src != root || perm->view_offs || perm->ne[0] != reshape->ne[1] || perm->ne[1] != reshape->ne[2] ||
            perm->ne[2] != 4608 || perm->ne[3] != 1 || perm->nb[0] != reshape->nb[1] || perm->nb[1] != reshape->nb[2] ||
            perm->nb[2] != root->nb[0] ||
            cont->view_src || !ggml_are_same_shape(cont, perm) || !ggml_is_contiguous(cont) ||
            scatter->view_src != cont || scatter->view_offs || !(scatter->flags & GGML_TENSOR_FLAG_META) ||
            !ggml_are_same_shape(scatter, cont) || !ggml_are_same_stride(scatter, cont)) {
        return false;
    }
    const auto split = ggml_backend_meta_get_split_state(scatter, true);
    if (split.axis != GGML_BACKEND_SPLIT_AXIS_2 || split.n_segments != 1 || split.nr[0] != 1 ||
            !std::all_of(split.ne, split.ne + 4, [](int64_t n) { return n == 1152; })) {
        return false;
    }
    // ggml flattens view_src. Only the two transform views can alias root, and every later cont alias must descend from scatter.
    for (int j = i + 1; j < graph->n_nodes; ++j) {
        const ggml_tensor * t = graph->nodes[j];
        if (t->view_src == root && t != reshape && t != perm) { return false; }
        if (t->view_src == cont) {
            while (t != scatter && t && t->view_src == cont) { t = t->src[0]; }
            if (t != scatter) { return false; }
        }
    }
    return true;
}

static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(cgraph->grads == nullptr);
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;

    // A cgraph evaluated again is replayed from the graphs its second evaluation captured, one launch a device, and the
    // host is out of the steps it launches one by one otherwise, each device's subgraph and the all-reduce after it. The
    // first evaluation runs as it is, so what the devices make once for the cgraph (pool memory, handles, scratch) is not
    // made in the capture. GGML_META_CAPTURE_LEGACY=1: every evaluation is launched step by step.
    static const bool capture_legacy = ggml_env_switch("GGML_META_CAPTURE_LEGACY");
    ggml_backend_meta_context::capture_state & cap = backend_ctx->capture;
    ggml_backend_meta_context::capture_state::graph * cg = nullptr;
    if (!capture_legacy && !cgraph->no_capture && n_backends > 1 && cgraph->uid != 0 && cap.available()) {
        backend_ctx->capture_sync_epochs();
        cg = &backend_ctx->capture_graph(cgraph->uid, cgraph->n_nodes, cgraph->uid_parent);
        if (!cg->execs.empty()) {
            if (backend_ctx->trace_graphs) {
                GGML_LOG_INFO("graph_trace layer=meta event=replay context=%p uid=%llu ranks=%zu nodes=%d\n",
                    (void *) backend_ctx, (unsigned long long) cgraph->uid, n_backends, cgraph->n_nodes);
            }
            backend_ctx->capture_launch(*cg);
            return GGML_STATUS_SUCCESS;
        }
    }

    // If the previous cgraph had a defined UID it can be used to skip rebuilding the subgraphs per simple backend, and so
    // can a cgraph evaluated before it whose steps were kept: the ones in use are set aside for theirs (kept_steps).
    bool needs_rebuild = (cgraph->uid == 0) || (cgraph->uid != backend_ctx->uid);
    if (needs_rebuild) {
        backend_ctx->steps_put();
        needs_rebuild = !backend_ctx->steps_take(cgraph->uid, cgraph->n_nodes);
        if (backend_ctx->trace_graphs) {
            GGML_LOG_INFO("graph_trace layer=meta event=steps context=%p uid=%llu source=%s nodes=%d kept=%zu\n",
                (void *) backend_ctx, (unsigned long long) cgraph->uid, needs_rebuild ? "built" : "kept", cgraph->n_nodes,
                backend_ctx->steps_kept.size());
        }
    }

    if (needs_rebuild) {
        size_t n_subgraphs  = 0;
        size_t max_tmp_size = 0;
        std::vector<int> offsets; // each subgraph's first node

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            bcj.nodes.assign(cgraph->n_nodes, nullptr);

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (ggml_backend_meta_is_host_view(node)) {
                    bcj.nodes[i] = node;
                    continue;
                }
                if (!ggml_backend_buffer_is_meta(node->buffer)) {
                    GGML_ABORT("tensor split: node %d %s (%s) is in buffer %s, not a meta buffer; view of %s (%s, buffer %s)",
                        i, node->name, ggml_op_name(node->op), node->buffer ? ggml_backend_buffer_name(node->buffer) : "none",
                        node->view_src ? node->view_src->name : "-", node->view_src ? ggml_op_name(node->view_src->op) : "-",
                        node->view_src && node->view_src->buffer ? ggml_backend_buffer_name(node->view_src->buffer) : "none");
                }
                bcj.nodes[i] = ggml_backend_meta_buffer_simple_tensor(node, j);
                if (bcj.nodes[i] == nullptr) {
                    GGML_ABORT("tensor split: node %d %s (%s, buffer %s) has no tensor on device %zu, it was not initialized "
                        "in its buffer; view of %s (%s)",
                        i, node->name, ggml_op_name(node->op), ggml_backend_buffer_name(node->buffer), j,
                        node->view_src ? node->view_src->name : "-", node->view_src ? ggml_op_name(node->view_src->op) : "-");
                }
            }
        }

        {
            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                ggml_tensor * node = cgraph->nodes[id];
                int32_t n_used = ggml_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (!ggml_backend_meta_is_host_view(next) && ggml_backend_meta_is_gather(next)) {
                            break;
                        }
                        if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (ggml_backend_meta_get_split_state(next->src[s], false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                skip_unrelated();
                if (id + 1 >= cgraph->n_nodes) {
                    return idr;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (n_used == 1 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                            ggml_backend_meta_get_split_state(next->src[2], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    }
                }
                // Chain of MULs with MIRRORED src[1]
                while (n_used == 1 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    skip_unrelated();
                    if (id + 1 >= cgraph->n_nodes) {
                        return idr;
                    }
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op == GGML_OP_MUL && next->src[0] == node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    } else {
                        break;
                    }
                }

                if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) || n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            auto get_i_delayed = [&](const int i) -> int {
                const int i_delayed = get_i_delayed_branch(i);
                ggml_tensor * node = cgraph->nodes[i_delayed];

                if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i_delayed) != 1) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    if (ggml_backend_meta_is_host_view(next)) {
                        continue;
                    }
                    // Never jump over an independent gather when combining reductions.
                    if (ggml_backend_meta_is_gather(next)) {
                        return i_delayed;
                    }
                    if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    ggml_tensor * other = cgraph->nodes[i_other_delayed];
                    if ((other->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                            ggml_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    ggml_tensor * sum = cgraph->nodes[i_other_delayed + 1];
                    if (sum->op != GGML_OP_ADD ||
                            !ggml_are_same_shape(node, other) || node->type != other->type || sum->type != node->type ||
                            !((sum->src[0] == node && sum->src[1] == other) ||
                              (sum->src[0] == other && sum->src[1] == node)) ||
                            ggml_backend_meta_get_split_state(sum, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return i_delayed;
                    }

                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        const bool compute       = bcj.nodes[i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = bcj.nodes[i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                        if (compute != compute_other) {
                            return i_delayed;
                        }
                    }
                    return i_other_delayed + 1;
                }
                return i_delayed;
            };

            // The elements each device reads of the reduction of node i, when its one reader is a scatter by rows
            // (ggml_backend_meta_scatter, a view of device j's own rows at their offset): only those need the sum there.
            using owned_layout = std::remove_reference_t<decltype(backend_ctx->owned)>::value_type;
            auto get_owned = [&](const int i) -> owned_layout {
                owned_layout owned;
                if (backend_ctx->comm_reduce_owned_rows && ggml_backend_meta_owned_hidden_rows(cgraph, i, n_backends)) {
                    owned.rows = true;
                    return owned;
                }
                ggml_tensor * node = cgraph->nodes[i];
                if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i) != 1 ||
                        !ggml_is_contiguous(node) || ggml_blck_size(node->type) != 1) {
                    return owned;
                }
                // every later node that reads node, directly or through a view of it, counts: one alone, the scatter
                ggml_tensor * reader = nullptr;
                for (int id = i + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    bool reads = next->view_src == node;
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        reads = reads || next->src[s] == node;
                    }
                    if (reads && reader != nullptr) {
                        return owned;
                    }
                    reader = reads ? next : reader;
                }
                if (reader == nullptr || reader->op != GGML_OP_RESHAPE || !(reader->flags & GGML_TENSOR_FLAG_META) ||
                        reader->view_src != node || reader->view_offs != 0 || !ggml_are_same_shape(reader, node) ||
                        !ggml_are_same_stride(reader, node)) {
                    return owned;
                }
                const ggml_backend_meta_split_state split = ggml_backend_meta_get_split_state(reader, /*assume_sync =*/ true);
                const int axis = split.axis;
                if (axis < 0 || axis >= GGML_MAX_DIMS || split.n_segments != 1 || split.nr[0] != 1 ||
                        node->nb[axis] % ggml_type_size(node->type) != 0) {
                    return owned;
                }
                for (int d = axis + 1; d < GGML_MAX_DIMS; d++) {
                    if (node->ne[d] != 1) {
                        return owned;
                    }
                }
                const int64_t per_row = (int64_t) (node->nb[axis] / ggml_type_size(node->type));
                int64_t total = 0;
                for (size_t j = 0; j < n_backends; j++) {
                    owned.begin[j] = total * per_row;
                    owned.len[j]   = split.ne[j] * per_row;
                    total += split.ne[j];
                }
                owned.valid = total == node->ne[axis];
                return owned;
            };

            backend_ctx->collectives.clear();
            backend_ctx->owned.clear();
            int i_start = 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                // a host view ends no step, but the graph's last node ends the last one whatever it is
                const bool host_view = ggml_backend_meta_is_host_view(node);
                const bool partial = !host_view &&
                    ggml_backend_meta_get_split_state(node, /*assume_sync =*/ false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL;
                // a gather ends its step too, and a gather follows it even after the last step
                const bool gather = !host_view && ggml_backend_meta_is_gather(node);
                if (partial || gather) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(node));
                }
                const bool new_subgraph = i + 1 == cgraph->n_nodes || partial || gather;
                if (!new_subgraph) {
                    continue;
                }

                const int i_delayed = gather ? i : get_i_delayed(i);
                // An observation can end a graph view at a partial tensor. Its consumer still needs the sum.
                using collective = ggml_backend_meta_context::collective;
                backend_ctx->collectives.push_back(gather ? collective::gather : partial ? collective::reduce : collective::none);

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
                // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
                //     its compute flag disabled and thus gets its data zeroed out.
                // If the AllReduce is delayed then the nodes until that point also need to have their compute flag disabled.
                if (i_delayed > i) {
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        if ((bcj.nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            for (int ii = i + 1; ii <= i_delayed; ii++) {
                                bcj.nodes[ii]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                            }
                        }
                    }
                }

                i = i_delayed;
                backend_ctx->owned.push_back(gather || i + 1 == cgraph->n_nodes ? owned_layout{} : get_owned(i));

                offsets.push_back(i_start);
                n_subgraphs++;
                i_start = i + 1;
            }
            GGML_ASSERT(i_start == cgraph->n_nodes);
            if (backend_ctx->trace_graphs) {
                using collective = ggml_backend_meta_context::collective;
                // a step's collective is on its last node; bytes are the whole tensor's, as one device holds it
                size_t n_reduce = 0, n_owned = 0, n_gather = 0, reduce_bytes = 0, gather_bytes = 0;
                for (size_t k = 0; k < backend_ctx->collectives.size(); ++k) {
                    const int last = k + 1 < offsets.size() ? offsets[k + 1] - 1 : cgraph->n_nodes - 1;
                    if (backend_ctx->collectives[k] == collective::reduce) {
                        n_reduce++;
                        n_owned += backend_ctx->owned[k].valid || backend_ctx->owned[k].rows;
                        reduce_bytes += ggml_nbytes(cgraph->nodes[last]);
                    } else if (backend_ctx->collectives[k] == collective::gather) {
                        n_gather++;
                        gather_bytes += ggml_nbytes(cgraph->nodes[last]);
                    }
                }
                GGML_LOG_INFO("graph_trace layer=meta event=collectives context=%p uid=%llu nodes=%d subgraphs=%zu "
                    "reduces=%zu owned=%zu reduce_bytes=%zu gathers=%zu gather_bytes=%zu\n",
                    (void *) backend_ctx, (unsigned long long) cgraph->uid, cgraph->n_nodes, n_subgraphs, n_reduce, n_owned,
                    reduce_bytes, n_gather, gather_bytes);
            }
        }

        backend_ctx->uid         = cgraph->uid;
        backend_ctx->n_nodes     = cgraph->n_nodes;
        backend_ctx->n_subgraphs = n_subgraphs;

        if (max_tmp_size > backend_ctx->max_tmp_size) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->n_reduce_steps; i++) {
                    bcj.bufs[i].reset(ggml_backend_alloc_buffer(bcj.backend, max_tmp_size));
                }
            }
            backend_ctx->max_tmp_size = max_tmp_size;
        }

        // the scratch of the reductions and gathers between the steps, for the most steps a cgraph has had
        if (n_subgraphs > backend_ctx->max_subgraphs) {
            backend_ctx->max_subgraphs = n_subgraphs;
            // tmp + ADD (+zeroing) graph per step and device; the generic gather: tmp, two views and a CPY graph per peer
            const size_t n_nodes_per_device = std::max(3 * backend_ctx->n_reduce_steps, 4 * (n_backends - 1));
            const size_t n_cgraphs_per_device = std::max(2 * backend_ctx->n_reduce_steps, n_backends - 1); // ADD ( + zeroing) graph per step and device
            const size_t mem_per_device_graphs_aux = n_cgraphs_per_device*backend_ctx->max_subgraphs*ggml_graph_overhead_custom(1, cgraph->grads);
            const size_t mem_per_device_nodes_aux = n_nodes_per_device*backend_ctx->max_subgraphs*ggml_tensor_overhead();
            const ggml_init_params params = {
                /*.mem_size   =*/ n_backends * (mem_per_device_graphs_aux + mem_per_device_nodes_aux),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            backend_ctx->ctx.reset(ggml_init(params));
            backend_ctx->cgraphs_aux.resize(n_backends*n_cgraphs_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->cgraphs_aux.size(); k++) {
                backend_ctx->cgraphs_aux[k] = ggml_new_graph_custom(backend_ctx->ctx.get(), 1, cgraph->grads);
            }
            backend_ctx->nodes_aux.resize(n_backends*n_nodes_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->nodes_aux.size(); k++) {
                backend_ctx->nodes_aux[k] = ggml_new_tensor_1d(backend_ctx->ctx.get(), GGML_TYPE_F32, 1);
            }
        }

        // each device's cgraph of each step, the size of the step: they stay with the steps when another cgraph's are
        // taken into use (steps_put)
        size_t mem_per_device_graphs_main = 0;
        for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
            const size_t i_node_stop = i_graph + 1 < n_subgraphs ? offsets[i_graph + 1] : cgraph->n_nodes;
            mem_per_device_graphs_main += ggml_graph_overhead_custom(i_node_stop - offsets[i_graph], /*grads =*/ false);
        }
        backend_ctx->ctx_steps.reset(n_subgraphs > 0 ? ggml_init({n_backends*mem_per_device_graphs_main, nullptr, true}) : nullptr);

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            bcj.cgraphs.assign(n_subgraphs, {});
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                const size_t i_node_start = offsets[i_graph];
                const size_t i_node_stop = i_graph + 1 < n_subgraphs ? offsets[i_graph + 1] : cgraph->n_nodes;
                ggml_cgraph * cgraph_ij = ggml_new_graph_custom(backend_ctx->ctx_steps.get(), i_node_stop - i_node_start, /*grads =*/ false);
                bcj.cgraphs[i_graph].cgraph_main = cgraph_ij;
                bcj.cgraphs[i_graph].offset      = (int) i_node_start;
                cgraph_ij->n_nodes = i_node_stop - i_node_start;
                for (size_t i_node = i_node_start; i_node < i_node_stop; i_node++) {
                    ggml_tensor * node_ij = bcj.nodes[i_node];
                    cgraph_ij->nodes[i_node - i_node_start] = node_ij;
                    const size_t hash_pos_orig = ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i_node]);
                    const size_t hash_pos_ij = ggml_hash_insert(&cgraph_ij->visited_hash_set, node_ij);
                    cgraph_ij->use_counts[hash_pos_ij] = cgraph->use_counts[hash_pos_orig];
                }
                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }
    }

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](ggml_tensor * t) -> ggml_tensor * {
        ggml_tensor * ret = backend_ctx->nodes_aux[ina++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        ggml_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < backend_ctx->max_tmp_size) {
            buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, backend_ctx->max_tmp_size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        ggml_cgraph * ret = backend_ctx->cgraphs_aux[iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](size_t i) -> ggml_status {
        std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node = bcj.cgraphs[i].cgraph_main->nodes[bcj.cgraphs[i].cgraph_main->n_nodes - 1];
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            if (ggml_nelements(node) > 0) {
                // fill with zeros directly so scaling by zero does not preserve NaN/Inf
                ggml_tensor * node_zero = get_node_aux(node);
                node_zero->op = GGML_OP_FILL;
                node_zero->src[0] = node;
                ggml_set_op_params_f32(node_zero, 0, 0.0f);
                node_zero->data = node->data;
                node_zero->buffer = node->buffer;
                node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;
                if ((node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_F16) || !ggml_is_contiguous(node) ||
                        !ggml_backend_supports_op(bcj.backend, node_zero)) {
                    node_zero->op = GGML_OP_SCALE;
                    static std::atomic<bool> warned{false};
                    if ((node->type == GGML_TYPE_F32 || node->type == GGML_TYPE_F16) && !warned.exchange(true)) {
                        GGML_LOG_WARN("%s: no fill for an uncomputed %s node of type %s on %s: zeroed by a scale, which keeps a NaN\n",
                                __func__, ggml_op_name(node->op), ggml_type_name(node->type), ggml_backend_name(bcj.backend));
                    }
                }

                step_cgraphs[j] = get_cgraph_aux();
                step_cgraphs[j]->nodes[0] = node_zero;
                step_cgraphs[j]->n_nodes = 1;
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];

            ggml_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            GGML_ASSERT(ggml_is_contiguous(node_src));
            GGML_ASSERT(ggml_is_contiguous(node_dst));

            ggml_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);

            ggml_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = GGML_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(node_red);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];

            ggml_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_dst);
        }

        return GGML_STATUS_SUCCESS;
    };

    // The gather after step i without the backends' allgather: each device copies every other device's tensor whole
    // into a buffer of its own, then that device's slice of it into its own tensor (a CPY of strided views), bit for bit.
    // The slice a device reads is one its owner never writes, so the copies can run while the owners take theirs.
    auto gather_fallback = [&](size_t i) -> ggml_status {
        const size_t i_node = (i + 1 < backend_ctx->n_subgraphs ?
            (size_t) backend_ctx->backend_configs[0].cgraphs[i + 1].offset : (size_t) cgraph->n_nodes) - 1;
        const ggml_tensor * gather = cgraph->nodes[i_node];
        const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(gather->src[0], /*assume_sync =*/ true);
        const int axis = split_state.axis;
        GGML_ASSERT(axis >= 0 && axis < GGML_MAX_DIMS);

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node_dst = bcj.cgraphs[i].cgraph_main->nodes[bcj.cgraphs[i].cgraph_main->n_nodes - 1];
            GGML_ASSERT(ggml_is_contiguous(node_dst));
            if (bcj.gather_bufs.size() < n_backends) {
                bcj.gather_bufs.resize(n_backends);
            }

            int64_t offset = ggml_get_op_params_i32(gather, 2*axis); // where the slices start in the whole
            for (size_t k = 0; k < n_backends; offset += split_state.ne[k], k++) {
                if (k == j || split_state.ne[k] == 0) {
                    continue;
                }
                auto & bck = backend_ctx->backend_configs[k];
                ggml_tensor * node_src = bck.cgraphs[i].cgraph_main->nodes[bck.cgraphs[i].cgraph_main->n_nodes - 1];

                ggml_tensor * node_tmp = get_node_aux(node_dst);
                ggml_backend_buffer_ptr & buf_ptr = bcj.gather_bufs[k];
                if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < ggml_nbytes(node_dst)) {
                    buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, backend_ctx->max_tmp_size));
                }
                node_tmp->buffer = buf_ptr.get();
                node_tmp->data   = ggml_backend_buffer_get_base(buf_ptr.get());
                ggml_backend_tensor_copy_async(bck.backend, bcj.backend, node_src, node_tmp);

                // device k's slice, in the copy and in this device's tensor
                ggml_tensor * slice_src = get_node_aux(node_dst);
                ggml_tensor * slice_dst = get_node_aux(node_dst);
                const size_t offs = (size_t) offset * node_dst->nb[axis];
                for (ggml_tensor * slice : {slice_src, slice_dst}) {
                    slice->ne[axis]  = split_state.ne[k];
                    slice->view_src  = slice == slice_src ? node_tmp : node_dst;
                    slice->view_offs = offs;
                    slice->buffer    = slice->view_src->buffer;
                    slice->data      = (char *) slice->view_src->data + offs;
                }

                ggml_tensor * node_cpy = get_node_aux(slice_dst);
                node_cpy->op        = GGML_OP_CPY;
                node_cpy->src[0]    = slice_src;
                node_cpy->src[1]    = slice_dst;
                node_cpy->view_src  = node_dst;
                node_cpy->view_offs = offs;
                node_cpy->buffer    = node_dst->buffer;
                node_cpy->data      = slice_dst->data;
                node_cpy->flags    |= GGML_TENSOR_FLAG_COMPUTE;

                ggml_cgraph * cgraph_aux = get_cgraph_aux();
                cgraph_aux->nodes[0] = node_cpy;
                cgraph_aux->n_nodes  = 1;
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, cgraph_aux);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    };

    auto compute_steps = [&](bool skip_inner_capture) -> ggml_status {
        // each device's subgraph of step i goes through device_run, which can queue it from the device's own thread; a
        // step of a few nodes stays with the calling thread, where handing it over costs more than queuing it
        const size_t step_threads_min_nodes = 8;
        std::vector<ggml_status> step_status(n_backends, GGML_STATUS_SUCCESS);
        size_t i = 0;
        const std::function<void(size_t)> step = [&](size_t j) {
            auto & bcj = backend_ctx->backend_configs[j];
            if (backend_ctx->graph_next != nullptr) {
                backend_ctx->graph_next(bcj.backend,
                    i + 1 < backend_ctx->n_subgraphs ? bcj.cgraphs[i + 1].cgraph_main : nullptr);
            }
            static const int ledger_subgraph = ggml_ledger_slot("meta.subgraph_us");
            const ggml_ledger_timer ledger_timer(ledger_subgraph);
            // Skip inner CUDA graph capture on unretained graphs and on the warmup step before outer capture.
            bcj.cgraphs[i].cgraph_main->no_capture = skip_inner_capture;
            step_status[j] = ggml_backend_graph_compute_async(bcj.backend, bcj.cgraphs[i].cgraph_main);
        };
        for (i = 0; i < backend_ctx->n_subgraphs; i++) {
            if ((size_t) backend_ctx->backend_configs[0].cgraphs[i].cgraph_main->n_nodes >= step_threads_min_nodes) {
                backend_ctx->device_run(step);
            } else {
                for (size_t j = 0; j < n_backends; j++) {
                    step(j);
                }
            }
            for (size_t j = 0; j < n_backends; j++) {
                if (step_status[j] != GGML_STATUS_SUCCESS) {
                    return step_status[j];
                }
            }

            if (n_backends > 1 && backend_ctx->collectives[i] == ggml_backend_meta_context::collective::gather) {
                static const int ledger_gather = ggml_ledger_slot("meta.gather_us");
                const ggml_ledger_timer ledger_timer(ledger_gather);
                bool backend_allgather_success = false;
                if (backend_ctx->comm_ctx && backend_ctx->comm_allgather) {
                    std::vector<ggml_tensor *> nodes;
                    nodes.reserve(n_backends);
                    for (size_t j = 0; j < n_backends; j++) {
                        ggml_cgraph * cgraph_ij = backend_ctx->backend_configs[j].cgraphs[i].cgraph_main;
                        nodes.push_back(cgraph_ij->nodes[cgraph_ij->n_nodes-1]);
                    }
                    backend_allgather_success = backend_ctx->comm_allgather(backend_ctx->comm_ctx, nodes.data());
                }
                if (!backend_allgather_success) {
                    static const int ledger_fallback = ggml_ledger_slot("meta.gather.fallback");
                    ggml_ledger_add(ledger_fallback, 1);
                    const ggml_status status = gather_fallback(i);
                    if (status != GGML_STATUS_SUCCESS) {
                        return status;
                    }
                }
            } else if (n_backends > 1 && backend_ctx->collectives[i] == ggml_backend_meta_context::collective::reduce) {
                static const int ledger_reduce = ggml_ledger_slot("meta.reduce_us");
                const ggml_ledger_timer ledger_timer(ledger_reduce);
                bool backend_allreduce_success = false;
                if (backend_ctx->comm_ctx) {
                    std::vector<ggml_tensor *> nodes;
                    std::vector<const ggml_cgraph *> next;
                    nodes.reserve(n_backends);
                    next.reserve(n_backends);
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        ggml_cgraph * cgraph_ij = bcj.cgraphs[i].cgraph_main;
                        nodes.push_back(cgraph_ij->nodes[cgraph_ij->n_nodes-1]);
                        if (i + 1 < backend_ctx->n_subgraphs) {
                            next.push_back(bcj.cgraphs[i + 1].cgraph_main);
                        }
                    }
                    // a reduction read only by a scatter by rows goes to each device's rows alone, where the comm can
                    const auto & owned = backend_ctx->owned[i];
                    backend_allreduce_success = owned.rows
                        ? backend_ctx->comm_reduce_owned_rows(backend_ctx->comm_ctx, nodes.data())
                        : owned.valid && backend_ctx->comm_reduce_owned &&
                                backend_ctx->comm_reduce_owned(backend_ctx->comm_ctx, nodes.data(), owned.begin, owned.len);
                    backend_allreduce_success = backend_allreduce_success || (backend_ctx->comm_allreduce_next && !next.empty()
                        ? backend_ctx->comm_allreduce_next(backend_ctx->comm_ctx, nodes.data(), next.data())
                        : backend_ctx->comm_allreduce(backend_ctx->comm_ctx, nodes.data()));
                }

                if (!backend_allreduce_success) {
                    static const int ledger_fallback = ggml_ledger_slot("meta.reduce.fallback");
                    ggml_ledger_add(ledger_fallback, 1);
                    const ggml_status status = allreduce_fallback(i);
                    if (status != GGML_STATUS_SUCCESS) {
                        return status;
                    }
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    };

    // the step that cannot be captured, each device's subgraph or the all-reduce after it, or -1 for none
    auto uncapturable_step = [&]() -> int {
        const auto refuse = [&](size_t step, int rank, const char * reason) {
            ggml_ledger_add(ggml_ledger_slot_of("meta.capture.refuse", reason), (int64_t) step);
            if (backend_ctx->trace_graphs) {
                GGML_LOG_INFO("graph_trace layer=meta event=refuse context=%p uid=%llu step=%zu rank=%d reason=%s\n",
                    (void *) backend_ctx, (unsigned long long) cgraph->uid, step, rank, reason);
            }
            return (int) step;
        };
        std::vector<ggml_tensor *> nodes(n_backends);
        for (size_t i = 0; i < backend_ctx->n_subgraphs; i++) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                ggml_cgraph * cgraph_ij = bcj.cgraphs[i].cgraph_main;
                if (!cap.graph_capturable(bcj.backend, cgraph_ij)) {
                    return refuse(i, (int) j, "backend_subgraph");
                }
                nodes[j] = cgraph_ij->nodes[cgraph_ij->n_nodes - 1];
            }
            if (backend_ctx->collectives[i] == ggml_backend_meta_context::collective::gather) {
                if (cap.allgather_capturable == nullptr || backend_ctx->comm_allgather == nullptr ||
                        !cap.allgather_capturable(backend_ctx->comm_ctx, nodes.data())) {
                    return refuse(i, -1, "allgather");
                }
            } else if (backend_ctx->collectives[i] == ggml_backend_meta_context::collective::reduce && !cap.allreduce_capturable(backend_ctx->comm_ctx, nodes.data())) {
                return refuse(i, -1, "allreduce");
            }
        }
        return -1;
    };

    if (cg != nullptr && !cg->refused && ++cg->n_evals == 2) {
        // A device with no room for the capture's executable (ggml_backend_capture_no_memory_t): the capture is put off
        // to the cgraph's next evaluation, and this one runs the steps.
        bool no_memory = false;
        for (size_t j = 0; cap.no_memory != nullptr && !no_memory && j < n_backends; j++) {
            no_memory = cap.no_memory(backend_ctx->backend_configs[j].backend);
        }
        const int step = no_memory ? -1 : uncapturable_step();
        cg->refused = step >= 0;
        if (no_memory) {
            cg->n_evals = 1;
            ggml_ledger_add(ggml_ledger_slot("meta.capture.defer.no_memory"), 1);
            if (backend_ctx->trace_graphs) {
                GGML_LOG_INFO("graph_trace layer=meta event=defer context=%p uid=%llu reason=no_memory\n",
                    (void *) backend_ctx, (unsigned long long) cgraph->uid);
            }
        } else if (cg->refused) {
            GGML_LOG_DEBUG("%s: %s: graph %llu not captured: step %d of %zu cannot be\n",
                __func__, backend_ctx->name.c_str(), (unsigned long long) cgraph->uid, step, backend_ctx->n_subgraphs);
        } else {
            for (size_t j = 0; j < n_backends; j++) {
                cap.begin(backend_ctx->backend_configs[j].backend);
            }
            const ggml_status status = compute_steps(/*skip_inner_capture=*/ true);
            // each device ends its capture and makes its executable, on its own thread where device_run has them: in
            // turn, four devices' executables of a target decode took 40 ms of host (Nov 10, 2026 box trace)
            std::vector<void *> execs(n_backends);
            backend_ctx->device_run([&](size_t j) {
                auto * rank_backend = backend_ctx->backend_configs[j].backend;
                execs[j] = cap.end_ranked ? cap.end_ranked(rank_backend, (int) j, cgraph->uid_parent, cgraph->uid) :
                    cap.end(rank_backend);
            });
            bool captured = true;
            for (size_t j = 0; j < n_backends; j++) {
                captured = captured && execs[j] != nullptr;
            }
            const bool epoch_changed = backend_ctx->capture_sync_epochs();
            if (status == GGML_STATUS_SUCCESS && captured && !epoch_changed) {
                cg->execs = std::move(execs);
                ggml_ledger_add(ggml_ledger_slot("meta.capture"), cgraph->n_nodes);
                if (backend_ctx->trace_graphs) {
                    GGML_LOG_INFO("graph_trace layer=meta event=capture context=%p uid=%llu ranks=%zu nodes=%d subgraphs=%zu\n",
                        (void *) backend_ctx, (unsigned long long) cgraph->uid, n_backends, cgraph->n_nodes, backend_ctx->n_subgraphs);
                }
                backend_ctx->capture_launch(*cg);
                return GGML_STATUS_SUCCESS;
            }
            // what was captured did not run: drop it, and run the steps
            for (size_t j = 0; j < n_backends; j++) {
                if (execs[j] != nullptr) {
                    cap.free(backend_ctx->backend_configs[j].backend, execs[j]);
                }
            }
            if (epoch_changed) {
                // capture_sync_epochs cleared capture.graphs, so cg is invalid; run uncaptured.
                cg = nullptr;
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                return compute_steps(/*skip_inner_capture=*/ cgraph->no_capture);
            }
            cg->refused = true;
            ggml_ledger_add(ggml_ledger_slot("meta.capture.refuse.capture_end"), 1);
            if (backend_ctx->trace_graphs) {
                GGML_LOG_INFO("graph_trace layer=meta event=refuse context=%p uid=%llu reason=capture_end status=%d\n",
                    (void *) backend_ctx, (unsigned long long) cgraph->uid, (int) status);
            }
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        }
    }

    return compute_steps(/*skip_inner_capture=*/ cgraph->no_capture || (cg != nullptr && !cg->refused));
}

static void ggml_backend_meta_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_event_context * event_ctx = (ggml_backend_meta_event_context *) event->context;
    GGML_ASSERT(event_ctx->simple_events.size() == n_backends);
    int64_t beg_ns[GGML_BACKEND_META_MAX_DEVICES] = {};
    int64_t end_ns[GGML_BACKEND_META_MAX_DEVICES] = {};
    for (size_t j = 0; j < n_backends; j++) {
        beg_ns[j] = ggml_backend_meta_steady_now_ns();
        ggml_backend_event_record(event_ctx->simple_events[j], ggml_backend_meta_simple_backend(backend, j));
        end_ns[j] = ggml_backend_meta_steady_now_ns();
    }
    const uint64_t all_mask = ggml_backend_meta_rank_all_mask(n_backends);
    std::lock_guard<std::mutex> lock(event_ctx->fold_mtx);
    const uint64_t gen = event_ctx->fold.step_generation;
    event_ctx->fold = {};
    event_ctx->fold.step_generation = gen;
    event_ctx->fold.expected_mask   = all_mask;
    event_ctx->fold.recorded_mask   = all_mask;
    event_ctx->fold.n_ranks         = (uint32_t) n_backends;
    event_ctx->fold.sealed          = true;
    for (size_t j = 0; j < n_backends; j++) {
        event_ctx->fold.enqueue_begin_ns[j] = beg_ns[j];
        event_ctx->fold.enqueue_end_ns[j]   = end_ns[j];
    }
}

static void ggml_backend_meta_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    const ggml_backend_meta_event_context * event_ctx = (const ggml_backend_meta_event_context *) event->context;
    GGML_ASSERT(event_ctx->simple_events.size() == n_backends);
    for (size_t j = 0; j < n_backends; j++) {
        ggml_backend_event_wait(ggml_backend_meta_simple_backend(backend, j), event_ctx->simple_events[j]);
    }
}

static const ggml_backend_i ggml_backend_meta_i = {
    /* .get_name                = */ ggml_backend_meta_get_name,
    /* .free                    = */ ggml_backend_meta_free,
    /* .set_tensor_async        = */ ggml_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_meta_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ ggml_backend_meta_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_meta_graph_compute,
    /* .event_record            = */ ggml_backend_meta_event_record,
    /* .event_wait              = */ ggml_backend_meta_event_wait,
    /* .graph_optimize          = */ nullptr,
    /* .set_tensor_n_async      = */ ggml_backend_meta_set_tensor_n_async,
};

bool ggml_backend_is_meta(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_meta_i.get_name;
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_meta_context * backend_ctx = new ggml_backend_meta_context(dev, params);

    ggml_backend_t backend = new struct ggml_backend;
    backend->guid    = ggml_backend_meta_guid();
    backend->iface   = ggml_backend_meta_i;
    backend->device  = dev;
    backend->context = backend_ctx;
    return backend;
}

size_t ggml_backend_meta_n_backends(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}

void ggml_backend_meta_retire_graph(ggml_backend_t meta_backend, uint64_t uid, uint64_t uid_parent) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) meta_backend->context;
    backend_ctx->retire_graph(uid, uid_parent);
}

static void ggml_backend_copy_simple_rows(
        ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst,
        int64_t src_row, int64_t dst_row, int64_t n_rows) {
    if (n_rows <= 0 || ggml_is_empty(src)) {
        return;
    }
    ggml_tensor sv = *src;
    ggml_tensor dv = *dst;
    sv.ne[1] = n_rows; sv.ne[2] = 1; sv.ne[3] = 1;
    dv.ne[1] = n_rows; dv.ne[2] = 1; dv.ne[3] = 1;
    sv.nb[2] = sv.nb[3] = sv.nb[1] * n_rows;
    dv.nb[2] = dv.nb[3] = dv.nb[1] * n_rows;
    const size_t src_off = (size_t) src_row * src->nb[1];
    const size_t dst_off = (size_t) dst_row * dst->nb[1];
    sv.data = (char *) src->data + src_off;
    dv.data = (char *) dst->data + dst_off;
    sv.view_src = const_cast<ggml_tensor *>(src->view_src ? src->view_src : src);
    dv.view_src = dst->view_src ? dst->view_src : dst;
    sv.view_offs = (src->view_src ? src->view_offs : 0) + src_off;
    dv.view_offs = (dst->view_src ? dst->view_offs : 0) + dst_off;
    if (backend != nullptr) {
        ggml_backend_tensor_copy_async(backend, backend, &sv, &dv);
    } else {
        ggml_backend_tensor_copy(&sv, &dv);
    }
}

bool ggml_backend_meta_copy_rows_async(
        ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst,
        int64_t src_row, int64_t dst_row, int64_t n_rows) {
    if (!src || !dst || src->type != dst->type || src->ne[0] != dst->ne[0] ||
            src->ne[2] != 1 || src->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) ||
            n_rows < 0 || src_row < 0 || dst_row < 0 ||
            src_row + n_rows > src->ne[1] || dst_row + n_rows > dst->ne[1]) {
        return false;
    }
    if (n_rows == 0) {
        return true;
    }

    ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (!src_buf || !dst_buf) {
        return false;
    }

    if (ggml_backend_buffer_is_meta(src_buf) || ggml_backend_buffer_is_meta(dst_buf)) {
        if (!ggml_backend_buffer_is_meta(src_buf) || !ggml_backend_buffer_is_meta(dst_buf) ||
                ggml_backend_buffer_get_type(src_buf) != ggml_backend_buffer_get_type(dst_buf)) {
            return false;
        }
        const size_t count = ggml_backend_meta_buffer_n_bufs(dst_buf);
        if (ggml_backend_meta_buffer_n_bufs(src_buf) != count) {
            return false;
        }
        const auto a = ggml_backend_meta_get_split_state(src, false);
        const auto b = ggml_backend_meta_get_split_state(dst, false);
        if (a.axis != b.axis) {
            return false;
        }
        if (a.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            if (a.axis != GGML_BACKEND_SPLIT_AXIS_0 || a.n_segments != b.n_segments) {
                return false;
            }
            for (size_t s = 0; s < a.n_segments; ++s) {
                if (a.nr[s] != b.nr[s]) {
                    return false;
                }
                for (size_t i = 0; i < count; ++i) {
                    if (a.ne[s*count + i] != b.ne[s*count + i]) {
                        return false;
                    }
                }
            }
        }
        const bool use_async = backend != nullptr && ggml_backend_is_meta(backend) &&
                ggml_backend_meta_n_backends(backend) == count;
        for (size_t i = 0; i < count; ++i) {
            const ggml_tensor * st_src = ggml_backend_meta_buffer_simple_tensor(src, i);
            ggml_tensor       * st_dst = ggml_backend_meta_buffer_simple_tensor(dst, i);
            if (ggml_is_empty(st_src)) {
                continue;
            }
            if (st_src->ne[0] != st_dst->ne[0] || st_src->nb[1] != st_dst->nb[1]) {
                return false;
            }
            ggml_backend_t sb = use_async ? ggml_backend_meta_simple_backend(backend, i) : nullptr;
            ggml_backend_copy_simple_rows(sb, st_src, st_dst, src_row, dst_row, n_rows);
        }
        return true;
    }

    ggml_backend_copy_simple_rows(backend, src, dst, src_row, dst_row, n_rows);
    return true;
}

bool ggml_backend_ignores_src(ggml_backend_t backend, const ggml_tensor * node, int src) {
    if (ggml_backend_is_meta(backend)) {
        if (!node->buffer || !ggml_backend_buffer_is_meta(node->buffer)) { return false; }
        for (size_t i = 0; i < ggml_backend_meta_n_backends(backend); ++i) {
            const auto * shard = ggml_backend_meta_buffer_simple_tensor(node, i);
            if (!shard || ggml_is_empty(shard) || !ggml_backend_ignores_src(ggml_backend_meta_simple_backend(backend, i), shard, src)) {
                return false;
            }
        }
        return true;
    }
    auto dev = ggml_backend_get_device(backend);
    auto reg = ggml_backend_dev_backend_reg(dev);
    auto ignores = reg ? (ggml_backend_ignores_src_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_ignores_src") : nullptr;
    return ignores && ignores(dev, node, src);
}

bool ggml_backend_dev_supports_swa_ring(ggml_backend_dev_t dev, ggml_type type) {
    if (ggml_backend_dev_is_meta(dev)) {
        for (size_t i = 0; i < ggml_backend_meta_dev_n_devs(dev); ++i) {
            if (!ggml_backend_dev_supports_swa_ring(ggml_backend_meta_dev_simple_dev(dev, i), type)) { return false; }
        }
        return true;
    }
    auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using capability = bool (*)(ggml_backend_dev_t, ggml_type);
    auto supports = reg ? (capability) ggml_backend_reg_get_proc_address(reg, "ggml_backend_swa_ring") : nullptr;
    return supports && supports(dev, type);
}
