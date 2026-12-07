"""Tests for scripts/inkling2/cptq_repair.py and the hot/cold GGUF verifier.

Run: pytest scripts/inkling2/test_cptq_repair.py -v
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cptq_repair as cr  # noqa: E402
import verify_hot_cold_gguf as vhc  # noqa: E402


# ---------------------------------------------------------------------------
# CPTQ repair operator
# ---------------------------------------------------------------------------

def test_identical_h_and_g_gives_identity():
    rng = np.random.default_rng(7)
    a = rng.standard_normal((24, 24))
    h = a.T @ a + 0.1 * np.eye(24)
    res = cr.compute_cptq_repair_operator(h, h.copy())
    assert res.c_eff.shape == (24, 24)
    np.testing.assert_allclose(res.c_eff, np.eye(24), atol=1e-12)
    assert res.rel_delta_rms == pytest.approx(0.0, abs=1e-12)
    assert not res.was_clamped
    assert res.lambda_repair == 0.0


def test_repair_reduces_activation_error():
    rng = np.random.default_rng(11)
    n_tok, dim, out_dim = 512, 32, 48
    x_ref = rng.standard_normal((n_tok, dim))
    a = np.eye(dim) + 0.08 * rng.standard_normal((dim, dim))
    x_q = x_ref @ a + 0.01 * rng.standard_normal((n_tok, dim))

    h = (x_q.T @ x_q) / n_tok
    g = (x_q.T @ x_ref) / n_tok
    w_ref = rng.standard_normal((out_dim, dim))

    res = cr.compute_cptq_repair_operator(h, g)
    w_star = w_ref @ res.c_eff.T  # numpy/GGML layout: (out, in) @ (in, in)^T

    err_before = np.linalg.norm(x_q @ w_ref.T - x_ref @ w_ref.T)
    err_after = np.linalg.norm(x_q @ w_star.T - x_ref @ w_ref.T)
    assert err_after < err_before


def test_repair_recovers_orthogonal_drift():
    rng = np.random.default_rng(13)
    n_tok, dim = 1024, 24
    x_ref = rng.standard_normal((n_tok, dim))
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    x_q = x_ref @ q  # pure rotation: same geometry, permuted coordinates

    h = (x_q.T @ x_q) / n_tok
    g = (x_q.T @ x_ref) / n_tok
    # undamped, uncapped solve: the repair is the exact inverse rotation
    res = cr.compute_cptq_repair_operator(h, g, damp_rel=1e-12, max_delta_rms=0.0)
    assert res.rel_delta_rms > 0.0
    w_ref = rng.standard_normal((16, dim))
    err_before = np.linalg.norm(x_q @ w_ref.T - x_ref @ w_ref.T)
    err_after = np.linalg.norm(x_q @ (w_ref @ res.c_eff.T).T - x_ref @ w_ref.T)
    assert err_after < 1e-6 * err_before


def test_repair_small_rotation_default_cap():
    # Givens rotation by theta: rel delta = sqrt(2(1-cos(theta)) * k / dim); keep it under the default cap
    rng = np.random.default_rng(13)
    n_tok, dim = 1024, 24
    x_ref = rng.standard_normal((n_tok, dim))
    theta = 0.5
    c, s = np.cos(theta), np.sin(theta)
    q = np.eye(dim)
    q[0, 0], q[0, 1], q[1, 0], q[1, 1] = c, -s, s, c  # one (0,1) Givens plane
    x_q = x_ref @ q

    h = (x_q.T @ x_q) / n_tok
    g = (x_q.T @ x_ref) / n_tok
    res = cr.compute_cptq_repair_operator(h, g)  # default damp/cap
    assert not res.was_clamped
    w_ref = rng.standard_normal((16, dim))
    err_before = np.linalg.norm(x_q @ w_ref.T - x_ref @ w_ref.T)
    err_after = np.linalg.norm(x_q @ (w_ref @ res.c_eff.T).T - x_ref @ w_ref.T)
    assert err_after < 0.5 * err_before


def test_trust_region_cap_is_enforced():
    rng = np.random.default_rng(17)
    n_tok, dim = 256, 32
    x_ref = rng.standard_normal((n_tok, dim))
    x_q = 5.0 * x_ref  # huge coherent drift -> uncapped delta >> cap

    h = (x_q.T @ x_q) / n_tok
    g = (x_q.T @ x_ref) / n_tok
    res = cr.compute_cptq_repair_operator(h, g, max_delta_rms=0.05)
    assert res.was_clamped
    assert res.rel_delta_rms <= 0.05 + 1e-12
    delta = res.c_eff - np.eye(dim)
    assert np.linalg.norm(delta) / math.sqrt(dim) <= 0.05 + 1e-12


def test_no_clamp_when_drift_small():
    rng = np.random.default_rng(19)
    x_ref = rng.standard_normal((256, 16))
    x_q = x_ref * 1.001
    h = (x_q.T @ x_q) / 256
    g = (x_q.T @ x_ref) / 256
    res = cr.compute_cptq_repair_operator(h, g, max_delta_rms=0.25)
    assert not res.was_clamped
    assert res.rel_delta_rms <= 0.25


def test_invalid_shapes_rejected():
    with pytest.raises(ValueError):
        cr.compute_cptq_repair_operator(np.eye(4, 5), np.eye(4))
    with pytest.raises(ValueError):
        cr.compute_cptq_repair_operator(np.eye(4), np.eye(5))


# ---------------------------------------------------------------------------
# RunningGramAccumulator
# ---------------------------------------------------------------------------

def test_streaming_matches_full_batch():
    rng = np.random.default_rng(23)
    x_q = rng.standard_normal((1000, 33))
    x_ref = rng.standard_normal((1000, 33))

    full = cr.RunningGramAccumulator(33)
    full.update(x_q, x_ref)
    h_full, g_full = full.grams()

    for chunk in (7, 64, 1000):
        acc = cr.RunningGramAccumulator(33)
        for i in range(0, 1000, chunk):
            acc.update(x_q[i:i + chunk], x_ref[i:i + chunk])
        h, g = acc.grams()
        assert acc.n_samples == 1000
        np.testing.assert_allclose(h, h_full, rtol=0, atol=1e-12)
        np.testing.assert_allclose(g, g_full, rtol=0, atol=1e-12)


def test_gram_normalization_and_symmetry():
    rng = np.random.default_rng(29)
    x_q = rng.standard_normal((50, 9))
    x_ref = rng.standard_normal((50, 9))
    acc = cr.RunningGramAccumulator(9)
    acc.update(x_q, x_ref)
    h, g = acc.grams()
    np.testing.assert_allclose(h, h.T, atol=1e-12)
    np.testing.assert_allclose(h, (x_q.T @ x_q) / 50, atol=1e-12)
    np.testing.assert_allclose(g, (x_q.T @ x_ref) / 50, atol=1e-12)


def test_diagnostics_rank_and_conditioning():
    rng = np.random.default_rng(31)
    basis = rng.standard_normal((16, 3))
    x = (rng.standard_normal((200, 3)) @ basis.T)  # rank-3 rows in 16-D
    acc = cr.RunningGramAccumulator(16)
    acc.update(x, x)
    diag = acc.diagnostics()
    assert diag["numerical_rank"] == 3
    assert diag["condition_number"] == math.inf
    assert diag["n_samples"] == 200
    assert diag["is_psd"]


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(37)
    acc = cr.RunningGramAccumulator(8)
    acc.update(rng.standard_normal((64, 8)), rng.standard_normal((64, 8)))
    path = acc.save(tmp_path / "gram.npz")
    loaded = cr.RunningGramAccumulator.load(path)
    assert loaded.n_samples == acc.n_samples
    h0, g0 = acc.grams()
    h1, g1 = loaded.grams()
    np.testing.assert_array_equal(h0, h1)
    np.testing.assert_array_equal(g0, g1)


def test_load_rejects_bad_archive(tmp_path):
    bad = tmp_path / "bad.npz"
    np.savez(bad, dim=np.int64(4))
    with pytest.raises(ValueError):
        cr.RunningGramAccumulator.load(bad)


def test_accumulator_rejects_bad_input():
    acc = cr.RunningGramAccumulator(4)
    with pytest.raises(ValueError):
        acc.update(np.ones((3, 5)), np.ones((3, 5)))
    with pytest.raises(ValueError):
        acc.update(np.full((3, 4), np.inf), np.ones((3, 4)))


# ---------------------------------------------------------------------------
# apply_cptq_to_expert_chunk
# ---------------------------------------------------------------------------

def test_apply_matches_direct_einsum():
    rng = np.random.default_rng(41)
    w = rng.standard_normal((3, 6, 4))          # (experts, out_dim, in_dim)
    c = np.eye(4) + 0.1 * rng.standard_normal((4, 4))
    out = cr.apply_cptq_to_expert_chunk(w, c, out_dtype=np.float64)
    expected = np.einsum("eoj,ij->eoi", w, c)   # out[e,o,i] = sum_j w[e,o,j] * C[i,j]
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)


def test_apply_chunked_matches_unchunked():
    rng = np.random.default_rng(43)
    w = rng.standard_normal((5, 70, 33))
    c = np.eye(33) + 0.05 * rng.standard_normal((33, 33))
    full = cr.apply_cptq_to_expert_chunk(w, c, expert_chunk=5, row_block=1000, out_dtype=np.float64)
    chunked = cr.apply_cptq_to_expert_chunk(w, c, expert_chunk=1, row_block=7, out_dtype=np.float64)
    np.testing.assert_allclose(full, chunked, rtol=0, atol=1e-12)


def test_apply_rejects_mismatched_operator():
    with pytest.raises(ValueError):
        cr.apply_cptq_to_expert_chunk(np.zeros((2, 3, 4)), np.eye(5))


# ---------------------------------------------------------------------------
# SITU / intermediates
# ---------------------------------------------------------------------------

def test_situ_matches_ggml_formula():
    rng = np.random.default_rng(47)
    g = rng.standard_normal((64,)) * 3
    u = rng.standard_normal((64,)) * 3
    beta, lb = 4.0, 25.0
    got = cr.situ_activation(g, u, beta, lb)
    act = beta * np.tanh(g / beta) / (1.0 + np.exp(-g))
    expected = act * (lb * np.tanh(u / lb))
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    # lb == 0 (or negative) path: up passes through untouched
    got2 = cr.situ_activation(g, u, beta, 0.0)
    np.testing.assert_allclose(got2, act * u, rtol=1e-12, atol=1e-12)


def test_compute_situ_intermediates_halves():
    rng = np.random.default_rng(53)
    gu = rng.standard_normal((5, 16))  # 5 tokens, 8 gate + 8 up
    m = cr.compute_situ_intermediates(gu, beta=4.0, linear_beta=25.0)
    assert m.shape == (5, 8)
    g, u = gu[:, :8], gu[:, 8:]
    np.testing.assert_allclose(m, cr.situ_activation(g, u, 4.0, 25.0), rtol=1e-12)


def test_compute_situ_intermediates_with_weights():
    rng = np.random.default_rng(59)
    gu = rng.standard_normal((7, 10))
    w = np.linspace(0.1, 1.0, 7)
    m = cr.compute_situ_intermediates(gu, weights=w)
    m_w = cr.compute_situ_intermediates(gu) * w[:, None]
    np.testing.assert_allclose(m, m_w, rtol=1e-12)


def test_compute_situ_intermediates_rejects_odd_last_dim():
    with pytest.raises(ValueError):
        cr.compute_situ_intermediates(np.zeros((2, 7)))


# ---------------------------------------------------------------------------
# hot/cold synthetic GGUF verifier
# ---------------------------------------------------------------------------

def test_hot_cold_roundtrip(tmp_path):
    built = vhc.build_fixture(tmp_path, seed=1234)
    assert built["uniform"].exists() and built["hot_cold"].exists()
    result = vhc.verify_pair(built["uniform"], built["hot_cold"], seed=1234, n_tokens=8, verbose=False)
    assert result["max_out_diff"] < 1e-5
    assert result["max_weight_diff"] < 1e-5


def test_hot_cold_metadata_and_cli(tmp_path):
    rc = vhc.main(["--out-dir", str(tmp_path), "--keep", "--seed", "99", "--n-tokens", "4"])
    assert rc == 0
    meta_u = vhc._load_metadata(tmp_path / "uniform.gguf")
    meta_h = vhc._load_metadata(tmp_path / "hot_cold.gguf")
    assert "inkling2.moe.hot_cold.e_hot" not in meta_u
    assert meta_h["inkling2.moe.hot_cold.e_hot"] == vhc.E_HOT
    assert list(meta_h["inkling2.moe.hot_cold.boundary_layers"]) == [0, 3]
    assert isinstance(meta_h["inkling2.moe.hot_cold.permutation_sha256"], str)
    # hot/cold split sizes are exactly e_hot / e_cold in the middle layers
    tensors = vhc._load_tensors(tmp_path / "hot_cold.gguf")
    assert tensors["blk.1.ffn_gate_up_exps.weight"].shape == (vhc.E_HOT, 2 * vhc.N_FF_EXP, vhc.N_EMBD)
    assert tensors["blk.1.ffn_gate_up_exps_cold.weight"].shape == (vhc.E_COLD, 2 * vhc.N_FF_EXP, vhc.N_EMBD)
    assert tensors["blk.0.ffn_gate_up_exps.weight"].shape == (vhc.N_EXPERT, 2 * vhc.N_FF_EXP, vhc.N_EMBD)
