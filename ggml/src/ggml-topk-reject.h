#pragma once

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__)
#define TK_INLINE static __host__ __device__ inline
#else
#define TK_INLINE static inline
#endif

TK_INLINE float topk_float(int32_t word) {
    float f;
    memcpy(&f, &word, sizeof(f));
    return f;
}

TK_INLINE double topk_double(const int32_t * data) {
    double d;
    memcpy(&d, data, sizeof(d));
    return d;
}

TK_INLINE double topk_weight(float z, float peak, float inv_temp) {
    if (isnan(z) || z == -INFINITY) { return 0; }
    return z == peak ? 1.0 : exp((double(z) - peak)*inv_temp);
}

TK_INLINE double topk_residual(float z, float peak, float inv_temp, double sum, double q) {
    const double w = topk_weight(z, peak, inv_temp);
    return q > 0 ? fmax(0.0, w - sum*q) : w;
}

struct topk_reject_plan {
    float peak;
    double sum;
    int token;     // Direct winner on acceptance or empty residual.
    int part;      // Otherwise this part walks its residual in token order.
    double target;
};

TK_INLINE topk_reject_plan topk_plan(const int32_t * stats, int sw, int parts, const int32_t * desc, float temp_inv) {
    topk_reject_plan plan = {-INFINITY, 0, -1, -1, 0};
    const int nq = desc[1] < sw - TK_Q ? desc[1] : sw - TK_Q;
    int best = 0;
    double qx = 0;
    float zx = -INFINITY;
    for (int b = 0; b < parts; ++b) {
        const int32_t * s = stats + int64_t(b)*sw;
        if (s[TK_END] <= s[TK_BEGIN]) { continue; }
        const float peak = topk_float(s[TK_PEAK]);
        if (peak > plan.peak) { plan.peak = peak; best = s[TK_BEST]; }
        if (desc[0] >= s[TK_BEGIN] && desc[0] < s[TK_END]) {
            for (int j = 0; j < nq; ++j) {
                if (desc[4 + 2*j] == desc[0]) { qx = topk_float(desc[5 + 2*j]); zx = topk_float(s[TK_Q + j]); break; }
            }
        }
    }
    if (plan.peak == -INFINITY) { plan.token = best; return plan; }
    for (int b = 0; b < parts; ++b) {
        const int32_t * s = stats + int64_t(b)*sw;
        if (s[TK_END] > s[TK_BEGIN]) {
            plan.sum += topk_double(s + TK_SUM)*topk_weight(topk_float(s[TK_PEAK]), plan.peak, temp_inv);
        }
    }
    const double px = topk_weight(zx, plan.peak, temp_inv)/plan.sum;
    if (qx > 0 && (px >= qx || double(topk_float(desc[2]))*qx < px)) {
        plan.token = desc[0];
        return plan;
    }

    const float global_peak = plan.peak;
    const double global_sum = plan.sum;
    double total = 0;
    for (int pass = 0; pass < 2; ++pass) {
        double target = topk_float(desc[3]) >= 1 ? INFINITY : total*topk_float(desc[3]);
        for (int b = 0; b < parts; ++b) {
            const int32_t * s = stats + int64_t(b)*sw;
            if (s[TK_END] <= s[TK_BEGIN]) { continue; }
            const float peak = topk_float(s[TK_PEAK]);
            const double scale = topk_weight(peak, global_peak, temp_inv);
            if (scale == 0) { continue; }
            const double norm = global_sum/scale;
            double r = topk_double(s + TK_OUT);
            for (int j = 0; j < nq; ++j) {
                const int id = desc[4 + 2*j];
                if (id >= s[TK_BEGIN] && id < s[TK_END]) {
                    r += topk_residual(topk_float(s[TK_Q + j]), peak, temp_inv, norm, topk_float(desc[5 + 2*j]));
                }
            }
            const double mass = r*scale;
            if (pass == 0) { total += mass; }
            else if (mass > 0) {
                plan.part = b;
                plan.peak = peak;
                plan.sum = norm;
                plan.target = target/scale;
                if (target < mass) { return plan; }
                target -= mass;
            }
        }
    }
    if (plan.part < 0) { plan.token = best; }
    return plan;
}

// Keep an unordered min-heap of the global k best. Compare float bits so signed zero ties and NaN payloads survive.
TK_INLINE uint64_t topk_record_key(uint64_t record, bool first_nan) {
    uint32_t bits = record >> 32;
    const uint32_t id = uint32_t(record);
    if (id == UINT32_MAX) { return 0; }
    if (bits == 0x80000000u) { bits = 0; }
    const bool nan = (bits & 0x7fffffffu) > 0x7f800000u;
    const uint32_t rank = nan ? (first_nan && !id ? UINT32_MAX : 0) : (bits >> 31 ? ~bits : bits ^ 0x80000000u);
    return (uint64_t(rank) << 32) | ~id;
}

TK_INLINE void topk_merge(const uint64_t * src, int parts, int k, bool single, bool first_nan, uint64_t * out) {
    for (int i = 0; i < k; ++i) { out[i] = UINT32_MAX; }
    const int n = single ? 1 : k;
    for (int b = 0; b < parts; ++b) {
        for (int i = 0; i < n; ++i) {
            const uint64_t rec = src[int64_t(b)*k + i];
            const uint64_t key = topk_record_key(rec, first_nan);
            if (key <= topk_record_key(out[0], first_nan)) { continue; }
            int h = 0;
            while (h < n/2) {
                int c = 2*h + 1;
                if (c + 1 < n && topk_record_key(out[c+1], first_nan) < topk_record_key(out[c], first_nan)) { ++c; }
                if (topk_record_key(out[c], first_nan) >= key) { break; }
                out[h] = out[c];
                h = c;
            }
            out[h] = rec;
        }
    }
}
#undef TK_INLINE
