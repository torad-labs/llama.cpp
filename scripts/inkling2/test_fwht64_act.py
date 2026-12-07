"""Block-64 Sylvester FWHT tests: exact math, weight rotation, TP4 commutativity, CUDA/CPU parity.

The CUDA/CPU parity test compiles situ-fwht64.cu + fwht64.h on the build box (on-box) and
compares kernel output against the CPU reference for n_ff in {64, 576, 2304}, D = 4608,
lb = 0 and lb > 0, and zero rows. Skipped when on-box is unavailable or FWHT64_SKIP_CUDA=1.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fwht64_weights import (  # noqa: E402
    GGUF_KEY_COLD_FWHT64,
    block_fwht64_last,
    rotate_expert_weights_block64,
    rotate_imatrix_in_sum2_block64,
    sylvester_h64,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

SITU_BETA = 1.702   # inkling2 situ_beta (gate softcap)
SITU_LB = 4.0       # any positive lb; exercises the lb > 0 branch


def situ_np(gate, up, beta, lb):
    act = beta * np.tanh(gate / beta) / (1.0 + np.exp(-gate))
    return act * (lb * np.tanh(up / lb) if lb > 0.0 else up)


def test_h64_exact_sylvester():
    h = sylvester_h64()
    assert h.shape == (64, 64)
    assert set(np.unique(h)) == {-0.125, 0.125}
    np.testing.assert_allclose(h, h.T, atol=0.0)  # symmetric
    prod = h @ h
    np.testing.assert_allclose(prod, np.eye(64), atol=1e-12)  # orthogonal


def test_block_fwht64_last_matches_blocks():
    rng = np.random.default_rng(84731)
    x = rng.standard_normal((5, 192)) * 0.7
    h = sylvester_h64()
    got = block_fwht64_last(x)
    want = np.empty_like(x)
    for b in range(3):
        want[:, b * 64:(b + 1) * 64] = x[:, b * 64:(b + 1) * 64] @ h
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_rotation_invariance_w_gu():
    rng = np.random.default_rng(84731)
    d_model = 4608
    x = rng.standard_normal((64, d_model)) / np.sqrt(d_model)
    w = rng.standard_normal((d_model, 256)) / np.sqrt(d_model)
    x_rot = block_fwht64_last(x)
    w_rot = rotate_expert_weights_block64(w, axis=0)
    lhs = x_rot @ w_rot
    rhs = x @ w
    assert np.max(np.abs(lhs - rhs)) < 1e-5


def test_rotation_invariance_w_dn():
    rng = np.random.default_rng(84731)
    i_dim = 2304
    mid = rng.standard_normal((64, i_dim)) / np.sqrt(i_dim)
    w = rng.standard_normal((i_dim, 512)) / np.sqrt(i_dim)
    mid_rot = block_fwht64_last(mid)
    w_rot = rotate_expert_weights_block64(w, axis=0)
    np.testing.assert_allclose(mid_rot @ w_rot, mid @ w, atol=1e-10, rtol=0, err_msg="dn rotation must preserve the dot product")


def test_situ_then_fwht_rotation_invariance():
    rng = np.random.default_rng(84731)
    i_dim = 2304
    g = rng.standard_normal((32, i_dim)) * 1.5
    u = rng.standard_normal((32, i_dim)) * 1.5
    w = rng.standard_normal((i_dim, 128)) / np.sqrt(i_dim)
    mid = situ_np(g, u, SITU_BETA, SITU_LB)
    mid_rot = block_fwht64_last(mid)
    w_rot = rotate_expert_weights_block64(w, axis=0)
    np.testing.assert_allclose(mid_rot @ w_rot, mid @ w, atol=1e-10, rtol=0)


def test_tp4_block_commutativity():
    rng = np.random.default_rng(84731)
    x = rng.standard_normal((16, 2304))  # I = 2304 = 4 x 576 = 4 x 9 x 64
    whole = block_fwht64_last(x)
    shards = [block_fwht64_last(x[:, s:s + 576]) for s in range(0, 2304, 576)]
    np.testing.assert_array_equal(whole, np.concatenate(shards, axis=1))


def test_zero_rows_stay_zero():
    h = sylvester_h64()
    x = np.zeros((3, 128))
    np.testing.assert_array_equal(block_fwht64_last(x), x)
    gu = np.zeros((2, 2 * 576))
    mid = situ_np(gu[:, :576], gu[:, 576:], SITU_BETA, SITU_LB)
    np.testing.assert_array_equal(mid, np.zeros_like(mid))


def test_rotate_expert_weights_matches_block_matmul():
    rng = np.random.default_rng(84731)
    w = rng.standard_normal((2, 128, 48))
    rot = rotate_expert_weights_block64(w, axis=1)
    h = sylvester_h64()
    h2 = np.block([[h, np.zeros((64, 64))], [np.zeros((64, 64)), h]])
    for e in range(2):
        np.testing.assert_allclose(rot[e], h2 @ w[e], atol=1e-10)


def test_rotate_imatrix_diagonal_mode():
    rng = np.random.default_rng(84731)
    s = rng.random(256) + 0.5
    out = rotate_imatrix_in_sum2_block64(s)
    # rotated diagonal equals the per-block mean, broadcast across the block
    want = np.repeat(s.reshape(4, 64).mean(axis=1, keepdims=True), 64, axis=1).reshape(-1)
    np.testing.assert_allclose(out, want, atol=1e-12)
    # and matches the exact diagonal of H diag(s) H^T
    h = sylvester_h64()
    for b in range(4):
        blk = s[b * 64:(b + 1) * 64]
        d = np.diag(h @ np.diag(blk) @ h.T)
        np.testing.assert_allclose(out[b * 64:(b + 1) * 64], d, atol=1e-12)


def test_rotate_imatrix_hessian_mode():
    rng = np.random.default_rng(84731)
    m = rng.standard_normal((128, 128))
    hb_full = m.T @ m  # 2 blocks of 64x64
    hb = np.stack([hb_full[i * 64:(i + 1) * 64, i * 64:(i + 1) * 64] for i in range(2)])
    out = rotate_imatrix_in_sum2_block64(None, hessian_blocks=hb)
    h = sylvester_h64()
    for b in range(2):
        np.testing.assert_allclose(out[b], h @ hb[b] @ h.T, atol=1e-8)


def test_gguf_key_constant():
    assert GGUF_KEY_COLD_FWHT64 == "inkling2.moe.hot_cold.cold_fwht64"


PARITY_MAIN_CU = r"""
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdarg>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <cstdint>

// situ-fwht64.cu's GGML_ASSERTs reference ggml_abort; the parity harness defines it instead of linking ggml-base.
extern "C" [[noreturn]] void ggml_abort(const char * file, int line, const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n[ggml_abort at %s:%d]\n", file, line);
    va_end(ap);
    abort();
}

#include "ggml/src/ggml-cuda/situ-fwht64.cuh"
#include "ggml/src/ggml-cpu/fwht64.h"

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static int failures = 0;

static void check(const char * what, float d) {
    bool ok = d < 1e-5f;
    printf("PARITY %-58s max_abs_diff=%.3e %s\n", what, d, ok ? "PASS" : "FAIL");
    if (!ok) failures++;
}

int main() {
    int dev = 0;
    cudaError_t err = cudaSetDevice(dev);
    if (err != cudaSuccess) { printf("FATAL no CUDA device: %s\n", cudaGetErrorString(err)); return 2; }

    std::mt19937 rng(20261206);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // ---- block_fwht64 vs CPU reference; row_dim in {64, 576, 4608}
    for (int64_t row_dim : {64, 576, 4608}) {
        for (int64_t n_rows : {1, 3, 17}) {
            std::vector<float> h_src(n_rows * row_dim);
            for (auto & v : h_src) v = dist(rng);
            std::vector<float> h_cpu(h_src.size()), h_gpu(h_src.size());
            ggml_cpu_block_fwht64_f32(h_src.data(), h_cpu.data(), n_rows, row_dim);
            float * d_src = nullptr, * d_dst = nullptr;
            cudaMalloc(&d_src, h_src.size() * 4);
            cudaMalloc(&d_dst, h_src.size() * 4);
            cudaMemcpy(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice);
            ggml_cuda_op_block_fwht64_f32(d_src, d_dst, n_rows, row_dim, 0);
            cudaMemcpy(h_gpu.data(), d_dst, h_gpu.size() * 4, cudaMemcpyDeviceToHost);
            char tag[128];
            snprintf(tag, sizeof tag, "block_fwht64 out-of-place row_dim=%lld rows=%lld", (long long) row_dim, (long long) n_rows);
            check(tag, max_abs_diff(h_cpu, h_gpu));
            // in-place: src == dst must match out-of-place
            cudaMemcpy(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice);
            ggml_cuda_op_block_fwht64_f32(d_src, d_src, n_rows, row_dim, 0);
            std::vector<float> h_inplace(h_src.size());
            cudaMemcpy(h_inplace.data(), d_src, h_src.size() * 4, cudaMemcpyDeviceToHost);
            snprintf(tag, sizeof tag, "block_fwht64 in-place     row_dim=%lld rows=%lld", (long long) row_dim, (long long) n_rows);
            check(tag, max_abs_diff(h_cpu, h_inplace));
            cudaFree(d_src);
            cudaFree(d_dst);
        }
    }

    // ---- fused SiTU + FWHT64 vs CPU reference; n_ff in {64, 576, 2304}; lb in {0, 4}
    const float beta = 1.702f;
    for (int64_t n_ff : {64, 576, 2304}) {
        for (float lb : {0.0f, 4.0f}) {
            for (int64_t n_rows : {1, 5, 33}) {
                std::vector<float> h_src(n_rows * 2 * n_ff);
                for (auto & v : h_src) v = dist(rng);
                // one all-zero row: absent cold-expert lanes must produce zeros
                for (int64_t i = 0; i < 2 * n_ff; ++i) h_src[(n_rows - 1) * 2 * n_ff + i] = 0.0f;
                std::vector<float> h_cpu(n_rows * n_ff), h_gpu(n_rows * n_ff);
                ggml_cpu_situ_fwht64_f32(h_src.data(), h_cpu.data(), n_rows, n_ff, beta, lb);
                float * d_src = nullptr, * d_dst = nullptr;
                cudaMalloc(&d_src, h_src.size() * 4);
                cudaMalloc(&d_dst, h_gpu.size() * 4);
                cudaMemcpy(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice);
                ggml_cuda_op_situ_fwht64_f32(d_src, d_dst, n_rows, n_ff, beta, lb, 0);
                cudaMemcpy(h_gpu.data(), d_dst, h_gpu.size() * 4, cudaMemcpyDeviceToHost);
                char tag[160];
                snprintf(tag, sizeof tag, "situ_fwht64 n_ff=%lld lb=%.1f rows=%lld (last row zeroed)", (long long) n_ff, lb, (long long) n_rows);
                check(tag, max_abs_diff(h_cpu, h_gpu));
                cudaFree(d_src);
                cudaFree(d_dst);
            }
        }
    }

    printf(failures ? "PARITY RESULT: FAIL (%d)\n" : "PARITY RESULT: PASS\n", failures);
    return failures ? 1 : 0;
}
"""


@pytest.mark.skipif(os.environ.get("FWHT64_SKIP_CUDA") == "1", reason="FWHT64_SKIP_CUDA=1")
def test_cuda_parity_on_buildbox(tmp_path):
    if shutil.which("on-box") is None:
        pytest.skip("on-box not available on this host")

    harness_dir = REPO_ROOT / ".fwht64-parity"
    if harness_dir.exists():
        shutil.rmtree(harness_dir)
    harness_dir.mkdir()
    main_cu = harness_dir / "main.cu"
    main_cu.write_text(PARITY_MAIN_CU)

    nvcc_cmd = (
        "nvcc -O2 -std=c++17 -arch=native -Xcompiler -ffunction-sections,-fdata-sections "
        "-I. -Iggml/include -Iggml/src -Iggml/src/ggml-cuda "
        ".fwht64-parity/main.cu ggml/src/ggml-cuda/situ-fwht64.cu "
        "-Xlinker --gc-sections -o .fwht64-parity/parity && ./.fwht64-parity/parity"
    )
    try:
        proc = subprocess.run(
            ["on-box", "bash", "-lc", nvcc_cmd],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=1800,
        )
    finally:
        shutil.rmtree(harness_dir, ignore_errors=True)

    print(proc.stdout)
    print(proc.stderr, file=sys.stderr)
    assert proc.returncode == 0, f"parity binary failed on build box (exit {proc.returncode})\n{proc.stdout}\n{proc.stderr}"
    for line in proc.stdout.splitlines():
        if line.startswith("PARITY "):
            assert "PASS" in line, line
