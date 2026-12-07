#!/usr/bin/env python3
"""Tests for the Hot/Cold W3/W4 MoE packing pipeline (scripts/inkling2/hot_cold_moe.py)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for p in (str(ROOT / "gguf-py"), str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import gguf
import hot_cold_moe
from hot_cold_moe import (
    build_permuted_imatrix,
    hot_cold_tensor_overrides,
    load_expert_route_counts,
    parse_boundary_layers,
    permutation_digest,
    plan_hot_cold_permutation,
    split_expert_chunks,
)


# ---------------------------------------------------------------------------
# 1. mathematical equivalence of the permuted/split MoE layer
# ---------------------------------------------------------------------------

def _softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _moe_forward(x, router_w, router_b, gate_up, down, top_k=2):
    """gate_up: (E, 2I, D); down: (E, D, I). gate = rows [0:I), up = rows [I:2I)."""
    E, two_i, d = gate_up.shape
    inter = two_i // 2
    logits = x @ router_w.T + router_b
    top = np.argsort(-logits, axis=-1)[:, :top_k]
    out = np.zeros_like(x)
    for s in range(x.shape[0]):
        chosen = top[s]
        weights = _softmax(logits[s][chosen])
        for w, e in zip(weights, chosen):
            h = x[s] @ gate_up[e].T
            act = _silu(h[:inter]) * h[inter:]
            out[s] += w * (act @ down[e].T)
    return out


def test_permuted_split_matches_original():
    rng = np.random.default_rng(1234)
    n_experts, d_model, inter, top_k = 8, 16, 12, 2
    n_hot, ep_ranks = 4, 2

    gate_up = rng.normal(size=(n_experts, 2 * inter, d_model)).astype(np.float64)
    down = rng.normal(size=(n_experts, d_model, inter)).astype(np.float64)
    router_w = rng.normal(size=(n_experts, d_model)).astype(np.float64)
    router_b = rng.normal(size=(n_experts,)).astype(np.float64)
    x = rng.normal(size=(5, d_model)).astype(np.float64)

    counts = np.array([900, 400, 300, 250, 200, 150, 80, 50], dtype=np.float64)
    perm, hot_coverage, ratio = plan_hot_cold_permutation(counts, e_hot=n_hot, ep_ranks=ep_ranks)
    assert sorted(perm) == list(range(n_experts))

    y_orig = _moe_forward(x, router_w, router_b, gate_up, down, top_k)

    # permuted router + split banks, as pack.py would emit them
    perm_arr = np.asarray(perm)
    router_w_p = router_w[perm_arr]
    router_b_p = router_b[perm_arr]
    gate_hot, gate_cold = gate_up[perm_arr[:n_hot]], gate_up[perm_arr[n_hot:]]
    down_hot, down_cold = down[perm_arr[:n_hot]], down[perm_arr[n_hot:]]

    # forward through the split representation: bank-local index k -> bank k // n_hot
    def split_forward(x):
        E = n_experts
        logits = x @ router_w_p.T + router_b_p
        top = np.argsort(-logits, axis=-1)[:, :top_k]
        out = np.zeros_like(x)
        for s in range(x.shape[0]):
            chosen = top[s]
            weights = _softmax(logits[s][chosen])
            for w, e in zip(weights, chosen):
                if e < n_hot:
                    gu, dn = gate_hot[e], down_hot[e]
                else:
                    gu, dn = gate_cold[e - n_hot], down_cold[e - n_hot]
                h = x[s] @ gu.T
                act = _silu(h[:inter]) * h[inter:]
                out[s] += w * (act @ dn.T)
        return out

    y_split = split_forward(x)
    max_abs = float(np.max(np.abs(y_orig - y_split)))
    assert max_abs < 1e-6, f"max abs diff {max_abs}"


# ---------------------------------------------------------------------------
# 2. EP rank balance on skewed (Zipfian) route counts
# ---------------------------------------------------------------------------

def _rank_loads(counts, perm, n_hot, ep_ranks):
    n = len(counts)
    cold = n - n_hot
    hot_chunk = n_hot // ep_ranks
    cold_chunk = cold // ep_ranks
    loads = []
    for r in range(ep_ranks):
        hot_slice = perm[r * hot_chunk:(r + 1) * hot_chunk]
        cold_slice = perm[n_hot + r * cold_chunk:n_hot + (r + 1) * cold_chunk]
        loads.append(float(counts[hot_slice].sum() + counts[cold_slice].sum()))
    return loads


def test_ep4_rank_balance_beats_naive():
    rng = np.random.default_rng(20261122)
    ranks = np.arange(1, 385)
    zipf = 5_000_000.0 / ranks**1.2
    noise = rng.lognormal(mean=0.0, sigma=0.25, size=384)
    counts = zipf * noise

    e_hot, ep_ranks = 64, 4
    perm, hot_coverage, ratio = plan_hot_cold_permutation(counts, e_hot=e_hot, ep_ranks=ep_ranks)

    # hot bank must be the top-64 by count (stable tie-break on index)
    assert sorted(perm[:e_hot]) == sorted(np.argsort(-counts, kind="stable")[:e_hot].tolist())
    # perm is a true permutation
    assert sorted(perm) == list(range(384))
    # coverage is plausible for this skew (top-64 of Zipf-1.2 carries most of the mass)
    assert 0.5 < hot_coverage <= 1.0

    balanced = _rank_loads(counts, perm, e_hot, ep_ranks)
    naive_perm = np.argsort(-counts, kind="stable").tolist()  # descending contiguous chunks
    naive = _rank_loads(counts, naive_perm, e_hot, ep_ranks)
    naive_ratio = max(naive) / min(naive)
    balanced_ratio = max(balanced) / min(balanced)

    assert math.isclose(balanced_ratio, ratio, rel_tol=1e-9)
    assert balanced_ratio < naive_ratio / 2.0, (
        f"balanced {balanced_ratio:.4f} vs naive {naive_ratio:.4f}: expected a wide margin")
    assert balanced_ratio < 1.35


def test_rank_balance_degenerate_counts():
    # all-zero counts: everything is trivially balanced, coverage is 0
    perm, coverage, ratio = plan_hot_cold_permutation(np.zeros(384), e_hot=64, ep_ranks=4)
    assert sorted(perm) == list(range(384))
    assert coverage == 0.0
    assert ratio == 1.0


# ---------------------------------------------------------------------------
# 3. permuted imatrix roundtrip
# ---------------------------------------------------------------------------

def _write_test_imatrix(path: Path, n_experts=8, per_layer=(0, 1, 2), width=6):
    writer = gguf.GGUFWriter(path, arch="imatrix")
    writer.add_key_value("imatrix.chunk_count", 1234, gguf.GGUFValueType.UINT32)
    writer.add_key_value("imatrix.chunk_size", 512, gguf.GGUFValueType.UINT32)
    writer.add_key_value("imatrix.datasets", ["unit-test"], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING)
    rng = np.random.default_rng(7)
    for il in per_layer:
        for base, w in (("ffn_gate_up_exps", width), ("ffn_down_exps", width)):
            sums = rng.random((n_experts, w), dtype=np.float32) + 0.5
            counts = (rng.integers(1, 500, size=n_experts)).astype(np.float32).reshape(n_experts, 1)
            writer.add_tensor(f"blk.{il}.{base}.weight.in_sum2", sums)
            writer.add_tensor(f"blk.{il}.{base}.weight.counts", counts)
    # a non-expert tensor that must pass through untouched
    writer.add_tensor("blk.0.attn_q.weight.in_sum2", rng.random((4, 6), dtype=np.float32) + 0.5)
    writer.add_tensor("blk.0.attn_q.weight.counts", np.full((1, 1), 77.0, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _read_imatrix(path):
    reader = gguf.GGUFReader(path)
    return {t.name: t for t in reader.tensors}, {k: f.contents() for k, f in reader.fields.items()}


def test_build_permuted_imatrix_roundtrip(tmp_path):
    src = tmp_path / "imatrix-in.gguf"
    dst = tmp_path / "imatrix-out.gguf"
    n_experts, e_hot, n_layers = 8, 3, 3
    _write_test_imatrix(src, n_experts=n_experts, per_layer=tuple(range(n_layers)))

    in_tensors, in_kv = _read_imatrix(src)
    perm = {0: [3, 0, 5, 1, 7, 2, 6, 4], 2: [7, 1, 0, 6, 5, 3, 2, 4]}  # layer 1 stays boundary-ish (not in perms)

    build_permuted_imatrix(src, dst, perm, e_hot, boundary_layers=(1,), n_layers=n_layers, n_experts=n_experts)
    out_tensors, out_kv = _read_imatrix(dst)

    # KV metadata carried over
    assert out_kv.get("imatrix.chunk_count") == 1234
    assert out_kv.get("imatrix.chunk_size") == 512
    assert out_kv.get("imatrix.datasets") == ["unit-test"]

    for il in (0, 2):
        p = perm[il]
        for base in ("ffn_gate_up_exps", "ffn_down_exps"):
            cold_base = base.replace("_exps", "_exps_cold")
            hot_sums = out_tensors[f"blk.{il}.{base}.weight.in_sum2"].data
            cold_sums = out_tensors[f"blk.{il}.{cold_base}.weight.in_sum2"].data
            src_sums = in_tensors[f"blk.{il}.{base}.weight.in_sum2"].data
            np.testing.assert_allclose(hot_sums, src_sums[p[:e_hot]], rtol=0, atol=0)
            np.testing.assert_allclose(cold_sums, src_sums[p[e_hot:]], rtol=0, atol=0)
            hot_counts = out_tensors[f"blk.{il}.{base}.weight.counts"].data.ravel()
            cold_counts = out_tensors[f"blk.{il}.{cold_base}.weight.counts"].data.ravel()
            src_counts = in_tensors[f"blk.{il}.{base}.weight.counts"].data.ravel()
            np.testing.assert_array_equal(hot_counts, src_counts[p[:e_hot]])
            np.testing.assert_array_equal(cold_counts, src_counts[p[e_hot:]])

    # boundary / non-permuted layer passes through verbatim
    np.testing.assert_array_equal(out_tensors["blk.1.ffn_gate_up_exps.weight.counts"].data,
                                  in_tensors["blk.1.ffn_gate_up_exps.weight.counts"].data)
    # non-expert tensor passes through verbatim
    np.testing.assert_array_equal(out_tensors["blk.0.attn_q.weight.in_sum2"].data,
                                  in_tensors["blk.0.attn_q.weight.in_sum2"].data)


def test_build_permuted_imatrix_requires_all_middle_layers(tmp_path):
    src = tmp_path / "imatrix-in.gguf"
    dst = tmp_path / "imatrix-out.gguf"
    _write_test_imatrix(src, n_experts=8, per_layer=(0,))
    with pytest.raises(ValueError, match="no expert entries"):
        build_permuted_imatrix(src, dst, {0: list(range(8)), 1: list(range(8))}, 3,
                               boundary_layers=(), n_layers=2, n_experts=8)


def test_split_expert_chunks():
    chunks = list(range(16))  # 8 experts x 2 chunks
    perm = [5, 0, 7, 1, 6, 2, 4, 3]
    hot, cold = split_expert_chunks(chunks, perm, e_hot=3, n_experts=8)
    assert hot == [10, 11, 0, 1, 14, 15]   # experts 5, 0, 7
    assert cold == [2, 3, 12, 13, 4, 5, 8, 9, 6, 7]


# ---------------------------------------------------------------------------
# 4. presets + CLI parsing
# ---------------------------------------------------------------------------

def test_presets_option_a():
    ovs = hot_cold_tensor_overrides("option-a", expert_down="k-quant", boundary_layers=(0, 1, 46, 47), n_layers=48)
    o = dict(kv.split("=", 1) for kv in ovs)
    assert o[r"blk\.0\.ffn_gate_up_exps\.weight"] == "q4_k"
    assert o[r"blk\.0\.ffn_down_exps\.weight"] == "q4_k"
    assert o[r"blk\.5\.ffn_gate_up_exps\.weight"] == "q4_k"
    assert o[r"blk\.5\.ffn_gate_up_exps_cold\.weight"] == "q3_k"
    assert o[r"blk\.5\.ffn_down_exps_cold\.weight"] == "q3_k"
    # boundary layers carry no cold overrides
    assert not any("cold" in k and any(f"blk\\.{b}\\." in k for b in (0, 1, 46, 47)) for k in o)
    assert len(ovs) == 48 * 2 + 44 * 2


def test_presets_expert_down_iq4_nl():
    ovs = hot_cold_tensor_overrides("option-a", expert_down="iq4_nl", boundary_layers=(0, 1, 46, 47), n_layers=48)
    o = dict(kv.split("=", 1) for kv in ovs)
    assert o[r"blk\.0\.ffn_down_exps\.weight"] == "q5_0"   # early layer keeps the q5 bump
    assert o[r"blk\.3\.ffn_down_exps\.weight"] == "iq4_nl"
    assert o[r"blk\.3\.ffn_gate_up_exps\.weight"] == "iq4_nl"
    assert o[r"blk\.3\.ffn_gate_up_exps_cold\.weight"] == "q3_k"


def test_presets_option_b():
    ovs = hot_cold_tensor_overrides("option-b", expert_down="k-quant", boundary_layers=(0, 1, 46, 47), n_layers=48)
    o = dict(kv.split("=", 1) for kv in ovs)
    assert o[r"blk\.2\.ffn_down_exps\.weight"] == "q5_k"          # layer 2, hot bank
    assert o[r"blk\.2\.ffn_down_exps_cold\.weight"] == "q5_k"     # all down, layer 2
    assert o[r"blk\.3\.ffn_down_exps\.weight"] == "q4_k"
    assert o[r"blk\.3\.ffn_down_exps_cold\.weight"] == "q4_k"     # all down, not just hot
    assert o[r"blk\.3\.ffn_gate_up_exps_cold\.weight"] == "q3_k"
    assert o[r"blk\.3\.ffn_gate_up_exps\.weight"] == "q4_k"


def test_presets_option_c():
    ovs = hot_cold_tensor_overrides("option-c", expert_down="k-quant", boundary_layers=(0, 1, 46, 47), n_layers=48)
    o = dict(kv.split("=", 1) for kv in ovs)
    assert o[r"blk\.7\.ffn_gate_up_exps_cold\.weight"] == "iq3_xxs"
    assert o[r"blk\.7\.ffn_down_exps_cold\.weight"] == "q3_k"
    assert o[r"blk\.7\.ffn_gate_up_exps\.weight"] == "q4_k"
    assert o[r"blk\.7\.ffn_down_exps\.weight"] == "q4_k"


def test_preset_patterns_do_not_cross_match_cold():
    import re
    for preset in ("option-a", "option-b", "option-c"):
        for kv in hot_cold_tensor_overrides(preset, expert_down="k-quant", boundary_layers=(), n_layers=2):
            pattern, _ = kv.split("=", 1)
            rx = re.compile(pattern)
            hot = "blk.0.ffn_gate_up_exps.weight"
            cold = "blk.0.ffn_gate_up_exps_cold.weight"
            down_hot = "blk.0.ffn_down_exps.weight"
            down_cold = "blk.0.ffn_down_exps_cold.weight"
            hits = [n for n in (hot, cold, down_hot, down_cold) if rx.search(n)]
            assert len(hits) <= 1, f"pattern {pattern} matches multiple tensors: {hits}"


def test_parse_boundary_layers():
    assert parse_boundary_layers("0,1,46,47") == (0, 1, 46, 47)
    assert parse_boundary_layers(" 3 , 3 , 7 ") == (3, 7)
    with pytest.raises(ValueError):
        parse_boundary_layers("")
    with pytest.raises(ValueError):
        parse_boundary_layers("-1,2")


def test_pack_cli_defaults():
    import pack
    args = pack.build_arg_parser().parse_args(
        ["src", "out.gguf", "--quantizer", "q", "--imatrix", "im.gguf", "--calibration", "test"])
    assert args.hot_cold == "none"
    assert args.e_hot == 64
    assert args.boundary_layers == "0,1,46,47"
    assert args.ep_ranks == 4
    assert args.route_hist is None
    args = pack.build_arg_parser().parse_args(
        ["src", "out.gguf", "--quantizer", "q", "--imatrix", "im.gguf", "--calibration", "test",
         "--hot-cold", "option-c", "--e-hot", "96", "--boundary-layers", "0,47", "--ep-ranks", "2",
         "--route-hist", "hist.json"])
    assert args.hot_cold == "option-c"
    assert args.e_hot == 96
    assert args.boundary_layers == "0,47"
    assert args.ep_ranks == 2
    assert str(args.route_hist) == "hist.json"


def test_permutation_digest_stable():
    d1 = permutation_digest({0: [1, 0, 2, 3], 2: [3, 2, 1, 0]}, 2, (1,), 2)
    d2 = permutation_digest({2: [3, 2, 1, 0], 0: [1, 0, 2, 3]}, 2, (1,), 2)
    assert d1 == d2  # key order independent
    assert len(d1) == 64


# ---------------------------------------------------------------------------
# 5. pack-time tensor surgery (LazyChunkedTensor split + router permute)
# ---------------------------------------------------------------------------

def _fake_lazy_tensor(chunks, shape):
    return gguf.LazyChunkedTensor(chunks, shape, np.float32)


def _collect(t):
    buf = []
    for chunk in t._ordered_chunks(1):
        buf.append(chunk)
    return np.concatenate(buf, axis=0).reshape(t.shape)


def test_apply_hot_cold_split_lazy_chunks():
    n_experts = 8
    # 2 row-chunks per expert, distinct constant per (expert, chunk)
    chunk_fns = []
    for e in range(n_experts):
        for r in range(2):
            chunk_fns.append((lambda e=e, r=r: np.full((2, 3), 10 * e + r, dtype=np.float32)))
    gate = _fake_lazy_tensor(chunk_fns, (n_experts, 4, 3))
    from gguf.gguf_writer import TensorInfo
    from gguf.constants import GGMLQuantizationType

    def info(t):
        return TensorInfo(shape=t.shape, dtype=GGMLQuantizationType.F32, nbytes=t.nbytes, tensor=t)

    tensors = {
        "blk.0.ffn_gate_up_exps.weight": info(gate),
        "blk.0.ffn_down_exps.weight": info(_fake_lazy_tensor(list(chunk_fns), (n_experts, 4, 3))),
        "blk.0.ffn_gate_inp.weight": info(_fake_lazy_tensor([], (n_experts, 2))),
        "blk.1.ffn_gate_up_exps.weight": info(gate),  # boundary-ish: must stay untouched
    }
    # router as a plain numpy array (the normal case after prepare_tensors)
    tensors["blk.0.ffn_gate_inp.weight"] = info(np.arange(16, dtype=np.float32).reshape(8, 2))
    tensors["blk.0.exp_probs_b.bias"] = info(np.arange(8, dtype=np.float32))

    perm = [5, 0, 7, 1, 6, 2, 4, 3]
    out = hot_cold_moe.apply_hot_cold_split(tensors, {0: perm}, e_hot=3, n_experts=n_experts)

    assert set(out) == {
        "blk.0.ffn_gate_up_exps.weight", "blk.0.ffn_gate_up_exps_cold.weight",
        "blk.0.ffn_down_exps.weight", "blk.0.ffn_down_exps_cold.weight",
        "blk.0.ffn_gate_inp.weight", "blk.0.exp_probs_b.bias",
        "blk.1.ffn_gate_up_exps.weight",
    }
    hot = _collect(out["blk.0.ffn_gate_up_exps.weight"].tensor)
    cold = _collect(out["blk.0.ffn_gate_up_exps_cold.weight"].tensor)
    # expert e rows filled with constant values; permuted order 5, 0, 7 ...
    for new_i, old_e in enumerate(perm[:3]):
        np.testing.assert_array_equal(hot[new_i], np.full((4, 3), 10 * old_e + 0, dtype=np.float32) +
                                      np.array([[0, 0, 0], [0, 0, 0], [1, 1, 1], [1, 1, 1]], dtype=np.float32))
    for j, old_e in enumerate(perm[3:]):
        block = cold[j]
        assert np.all(block[:2] == 10 * old_e) and np.all(block[2:] == 10 * old_e + 1)
    np.testing.assert_array_equal(out["blk.0.ffn_gate_inp.weight"].tensor[:, 0],
                                  np.array([10, 0, 14, 2, 12, 4, 8, 6], dtype=np.float32))
    np.testing.assert_array_equal(out["blk.0.exp_probs_b.bias"].tensor,
                                  np.array(perm, dtype=np.float32))
    # boundary tensor untouched (same object)
    assert out["blk.1.ffn_gate_up_exps.weight"] is tensors["blk.1.ffn_gate_up_exps.weight"]


def test_check_imatrix_accepts_cold_tensors(tmp_path):
    import pack
    from gguf.gguf_writer import TensorInfo
    from gguf.constants import GGMLQuantizationType

    # minimal imatrix with hot+cold expert entries, all counts > 0
    src = tmp_path / "im.gguf"
    writer = gguf.GGUFWriter(src, arch="imatrix")
    for il in (0,):
        for base, n in (("ffn_gate_up_exps", 6), ("ffn_down_exps", 6)):
            writer.add_tensor(f"blk.{il}.{base}.weight.in_sum2", np.ones((4, 6), dtype=np.float32))
            writer.add_tensor(f"blk.{il}.{base}.weight.counts", np.full((4, 1), 10.0, dtype=np.float32))
        writer.add_tensor(f"blk.{il}.ffn_gate_up_exps_cold.weight.in_sum2", np.ones((2, 6), dtype=np.float32))
        writer.add_tensor(f"blk.{il}.ffn_gate_up_exps_cold.weight.counts", np.full((2, 1), 7.0, dtype=np.float32))
        writer.add_tensor(f"blk.{il}.ffn_down_exps_cold.weight.in_sum2", np.ones((2, 6), dtype=np.float32))
        writer.add_tensor(f"blk.{il}.ffn_down_exps_cold.weight.counts", np.full((2, 1), 7.0, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    def info(shape):
        return TensorInfo(shape=shape, dtype=GGMLQuantizationType.F32, nbytes=int(np.prod(shape)) * 4, tensor=None)

    tensors = {
        "blk.0.ffn_gate_up_exps.weight": info((4, 2, 6)),
        "blk.0.ffn_gate_up_exps_cold.weight": info((2, 2, 6)),
        "blk.0.ffn_down_exps.weight": info((4, 2, 6)),
        "blk.0.ffn_down_exps_cold.weight": info((2, 2, 6)),
        "blk.0.attn_q.weight": info((12, 6)),  # non-expert: ignored
    }
    assert pack.check_imatrix(src, tensors) == 0


# ---------------------------------------------------------------------------
# 6. stream path: descriptor -> stub quantizer -> raw bytes, end to end
# ---------------------------------------------------------------------------

_STUB_QUANTIZER = r"""
import hashlib, json, sys
import gguf

desc, out_manifest = sys.argv[1], sys.argv[2]
reader = gguf.GGUFReader(desc)
manifest = {}
for t in reversed(reader.tensors):  # deliberately reverse order: pack must match by name
    sys.stdout.write(f"LLAMA_TENSOR\t{t.name}\n")
    sys.stdout.flush()
    data = sys.stdin.buffer.read(t.n_bytes)
    if len(data) != t.n_bytes:
        sys.exit(f"short read for {t.name}: {len(data)} of {t.n_bytes}")
    manifest[t.name] = {"nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
with open(out_manifest, "w") as f:
    json.dump(manifest, f)
"""


def test_stream_quantize_roundtrip(tmp_path):
    import hashlib
    import os
    import pack

    perm = [5, 0, 7, 1, 6, 2, 4, 3]
    n_exp, e_hot = 8, 3
    base_gate = np.arange(n_exp * 4 * 3, dtype=np.float32).reshape(n_exp, 4, 3) + 1.0
    base_down = np.arange(n_exp * 4 * 3, dtype=np.float32).reshape(n_exp, 4, 3) + 1000.0

    # two experts differ only via perm; build lazy chunks mirroring dequant_model's layout
    def make_chunks(arr):
        fns = []
        for e in range(arr.shape[0]):
            for r0 in range(0, arr.shape[1], 2):
                chunk = np.ascontiguousarray(arr[e, r0:r0 + 2])
                fns.append(lambda chunk=chunk: chunk.copy())
        return gguf.LazyChunkedTensor(fns, arr.shape, np.float32)

    writer = gguf.GGUFWriter(tmp_path / "descriptor.gguf", arch="inkling2")
    writer.add_tensor("blk.0.ffn_gate_up_exps.weight", make_chunks(base_gate))
    writer.add_tensor("blk.0.ffn_down_exps.weight", make_chunks(base_down))
    writer.add_tensor("blk.0.ffn_gate_inp.weight", np.arange(n_exp * 6, dtype=np.float32).reshape(n_exp, 6))
    writer.add_tensor("blk.0.exp_probs_b.bias", np.arange(n_exp, dtype=np.float32))
    tensors = writer.tensors[0]
    hot_cold_moe.apply_hot_cold_split(tensors, {0: perm}, e_hot=e_hot, n_experts=n_exp)
    desc = tmp_path / "descriptor.gguf"
    pack.write_descriptors(writer, desc)

    stub = tmp_path / "stub_quantizer.py"
    stub.write_text(_STUB_QUANTIZER)
    out_manifest = tmp_path / "manifest.json"
    old_pythonpath = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT / "gguf-py"), old_pythonpath or ""]))
    try:
        pack.stream_quantize([sys.executable, str(stub), str(desc), str(out_manifest)], tensors)
    finally:
        if old_pythonpath is None:
            del os.environ["PYTHONPATH"]
        else:
            os.environ["PYTHONPATH"] = old_pythonpath

    manifest = json.loads(out_manifest.read_text())
    expected = {
        "blk.0.exp_probs_b.bias": np.ascontiguousarray(np.arange(n_exp, dtype=np.float32)[perm]).tobytes(),
        "blk.0.ffn_gate_up_exps.weight": np.ascontiguousarray(base_gate[perm[:e_hot]]).tobytes(),
        "blk.0.ffn_gate_up_exps_cold.weight": np.ascontiguousarray(base_gate[perm[e_hot:]]).tobytes(),
        "blk.0.ffn_down_exps.weight": np.ascontiguousarray(base_down[perm[:e_hot]]).tobytes(),
        "blk.0.ffn_down_exps_cold.weight": np.ascontiguousarray(base_down[perm[e_hot:]]).tobytes(),
        "blk.0.ffn_gate_inp.weight": np.arange(n_exp * 6, dtype=np.float32).reshape(n_exp, 6)[perm].tobytes(),
    }
    assert set(manifest) == set(expected)
    for name, blob in expected.items():
        assert manifest[name]["nbytes"] == len(blob), name
        assert manifest[name]["sha256"] == hashlib.sha256(blob).hexdigest(), name


def test_bare_hot_cold_flag_defaults_to_option_a():
    import pack
    args = pack.build_arg_parser().parse_args(
        ["src", "out.gguf", "--quantizer", "q", "--imatrix", "im.gguf", "--calibration", "test", "--hot-cold"])
    assert args.hot_cold == "option-a"


def test_bf16_lazy_chunked_split_and_lazy_numpy_router_fold(tmp_path):
    """Production pack path: BF16-encoded LazyChunkedTensor experts + LazyNumpyTensor router + cold_fwht64."""
    import io
    import pack
    import fwht64_weights

    rng = np.random.default_rng(20261206)
    n_exp, e_hot, rows, cols = 8, 4, 4, 64
    perm = [5, 0, 7, 1, 6, 2, 4, 3]

    gu_f32 = rng.standard_normal((n_exp, rows, cols)).astype(np.float32)
    dn_f32 = rng.standard_normal((n_exp, rows, cols)).astype(np.float32)
    router_f32 = rng.standard_normal((n_exp, cols)).astype(np.float32)
    bias_f32 = rng.standard_normal((n_exp,)).astype(np.float32)

    def make_bf16_chunks(arr):
        fns = [lambda e=e: arr[e:e + 1].copy() for e in range(arr.shape[0])]
        return gguf.LazyChunkedTensor(fns, arr.shape, np.float32).quantize(gguf.GGMLQuantizationType.BF16)

    # Wrap router and bias in LazyNumpyTensor just like conversion/base.py does
    router_lazy = gguf.LazyNumpyTensor(
        meta=gguf.LazyNumpyTensor.meta_with_dtype_and_shape(np.float32, router_f32.shape),
        args=(router_f32,),
        func=lambda a: a.copy(),
    )
    bias_lazy = gguf.LazyNumpyTensor(
        meta=gguf.LazyNumpyTensor.meta_with_dtype_and_shape(np.float32, bias_f32.shape),
        args=(bias_f32,),
        func=lambda a: a.copy(),
    )

    writer = gguf.GGUFWriter(tmp_path / "bf16-desc.gguf", arch="inkling2")
    writer.add_tensor("blk.0.ffn_gate_up_exps.weight", make_bf16_chunks(gu_f32),
                      raw_dtype=gguf.GGMLQuantizationType.BF16)
    writer.add_tensor("blk.0.ffn_down_exps.weight", make_bf16_chunks(dn_f32),
                      raw_dtype=gguf.GGMLQuantizationType.BF16)
    writer.add_tensor("blk.0.ffn_gate_inp.weight", router_lazy)
    writer.add_tensor("blk.0.exp_probs_b.bias", bias_lazy)

    tensors = writer.tensors[0]
    hot_cold_moe.apply_hot_cold_split(tensors, {0: perm}, e_hot=e_hot, n_experts=n_exp, cold_fwht64=True)

    # Logical TensorInfo shapes stay in element units (cols == 64), NOT byte-doubled 128
    assert tensors["blk.0.ffn_gate_up_exps.weight"].shape == (e_hot, rows, cols)
    assert tensors["blk.0.ffn_gate_up_exps_cold.weight"].shape == (n_exp - e_hot, rows, cols)
    assert tensors["blk.0.ffn_gate_up_exps.weight"].tensor._qtype == gguf.GGMLQuantizationType.BF16
    assert tensors["blk.0.ffn_gate_up_exps_cold.weight"].tensor._qtype == gguf.GGMLQuantizationType.BF16

    # Streamed bytes must match BF16-quantized hot and BF16-quantized H_64-rotated cold experts
    hot_bin = tmp_path / "hot.bin"
    with hot_bin.open("wb") as fh:
        tensors["blk.0.ffn_gate_up_exps.weight"].tensor.tofile(fh)
    want_hot = gguf.quants.quantize(np.ascontiguousarray(gu_f32[perm[:e_hot]]), gguf.GGMLQuantizationType.BF16).tobytes()
    assert hot_bin.read_bytes() == want_hot

    cold_bin = tmp_path / "cold.bin"
    with cold_bin.open("wb") as fh:
        tensors["blk.0.ffn_gate_up_exps_cold.weight"].tensor.tofile(fh)
    rot_cold = fwht64_weights.block_fwht64_last(gu_f32[perm[e_hot:]], dtype=np.float32)
    want_cold = gguf.quants.quantize(np.ascontiguousarray(rot_cold), gguf.GGMLQuantizationType.BF16).tobytes()
    assert cold_bin.read_bytes() == want_cold

    # LazyNumpyTensor router & bias must serialize real learned values (never _meta zeros)
    np.testing.assert_allclose(tensors["blk.0.ffn_gate_inp.weight"].tensor, router_f32[perm], atol=0.0)
    np.testing.assert_allclose(tensors["blk.0.exp_probs_b.bias"].tensor, bias_f32[perm], atol=0.0)
    assert np.any(tensors["blk.0.ffn_gate_inp.weight"].tensor != 0.0)

    # Permuted imatrix with .in_sum + .in_sum2 + .counts must pass pack.check_imatrix and rotate cold .in_sum
    im_in = tmp_path / "im_in.gguf"
    im_out = tmp_path / "im_out.gguf"
    imw = gguf.GGUFWriter(im_in, arch="imatrix")
    for kind in ("ffn_gate_up_exps", "ffn_down_exps"):
        s2 = rng.uniform(0.1, 2.0, size=(n_exp, cols)).astype(np.float32)
        s1 = np.zeros((n_exp, cols), dtype=np.float32)
        s1[:, 0] = 1.0  # one-hot first moment: H_64 maps [1,0,...,0] -> [1/8,...,1/8]
        cnt = np.arange(1, n_exp + 1, dtype=np.float32)
        imw.add_tensor(f"blk.0.{kind}.weight.in_sum2", s2)
        imw.add_tensor(f"blk.0.{kind}.weight.in_sum", s1)
        imw.add_tensor(f"blk.0.{kind}.weight.counts", cnt)
    imw.write_header_to_file()
    imw.write_kv_data_to_file()
    imw.write_tensors_to_file()
    imw.close()

    hot_cold_moe.build_permuted_imatrix(im_in, im_out, {0: perm}, e_hot=e_hot, boundary_layers=(),
                                        n_layers=1, n_experts=n_exp, cold_fwht64=True)
    assert pack.check_imatrix(im_out, tensors) == 0

    imr = gguf.GGUFReader(im_out)
    by_name = {t.name: np.array(t.data) for t in imr.tensors}
    # Hot .in_sum stays one-hot; cold .in_sum is rotated to constant +1/8 across each 64-block
    np.testing.assert_allclose(by_name["blk.0.ffn_gate_up_exps.weight.in_sum"][:, 0], 1.0, atol=1e-6)
    np.testing.assert_allclose(by_name["blk.0.ffn_gate_up_exps.weight.in_sum"][:, 1:], 0.0, atol=1e-6)
    np.testing.assert_allclose(by_name["blk.0.ffn_gate_up_exps_cold.weight.in_sum"], 0.125, atol=1e-6)
    np.testing.assert_allclose(by_name["blk.0.ffn_gate_up_exps_cold.weight.counts"],
                               np.arange(1, n_exp + 1, dtype=np.float32)[perm[e_hot:]], atol=0.0)


def test_non_chunked_expert_split_is_lazy_and_rejects_monolithic_lazy_numpy():
    from gguf.gguf_writer import TensorInfo
    from gguf.constants import GGMLQuantizationType
    import fwht64_weights

    rng = np.random.default_rng(999)
    n_exp, e_hot, rows, cols = 6, 2, 4, 64
    perm = [3, 1, 5, 0, 4, 2]
    arr = rng.standard_normal((n_exp, rows, cols)).astype(np.float32)

    info = TensorInfo(shape=arr.shape, dtype=GGMLQuantizationType.F32, nbytes=arr.nbytes, tensor=arr)
    hot_info, cold_info = hot_cold_moe._split_expert_tensor(info, perm, e_hot, n_exp, cold_fwht64=True)
    assert isinstance(hot_info.tensor, gguf.LazyChunkedTensor)
    assert isinstance(cold_info.tensor, gguf.LazyChunkedTensor)
    np.testing.assert_allclose(_collect(hot_info.tensor), arr[perm[:e_hot]], atol=0.0)
    np.testing.assert_allclose(
        _collect(cold_info.tensor),
        fwht64_weights.block_fwht64_last(arr[perm[e_hot:]], dtype=np.float32),
        atol=1e-6,
    )

    lazy_mono = gguf.LazyNumpyTensor(
        meta=gguf.LazyNumpyTensor.meta_with_dtype_and_shape(np.float32, arr.shape),
        args=(arr,),
        func=lambda a: a.copy(),
    )
    mono_info = TensorInfo(shape=arr.shape, dtype=GGMLQuantizationType.F32, nbytes=arr.nbytes, tensor=lazy_mono)
    with pytest.raises(TypeError, match="LazyChunkedTensor"):
        hot_cold_moe._split_expert_tensor(mono_info, perm, e_hot, n_exp)
