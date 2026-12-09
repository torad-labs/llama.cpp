#!/usr/bin/env python3 -I
"""W4A8 weight-only error study for the Inkling-2-Small NVFP4 expert weights.

Questions (from the TPU frame-of-reference thread):
  1. Does per-channel symmetric int4 beat group-wise (G96-style) int4 on these tensors?
  2. Does a 128-point Hadamard rotation on the input dim shrink int4 error further (block-128 H)?
  3. How far is int8 from bf16 (sanity floor)?

Reference = the weights exactly as the pack serves them: NVFP4 dequantized to fp32 using the
recipe in conversion/inkling2.py (`_dequant_expert_chunk`). Everything is range-downloaded from
the pinned abliterated revision; no shard is kept locally beyond the tensors being measured.

Usage: python3 -I scripts/inkling2/w4a8_h128_eval.py [--layers 0,16,32,47] [--experts 0,1,2,137,255,383]
"""
import argparse
import json
import math
import os
import struct
import sys
import time
import urllib.request

import numpy as np

REPO = "benthecarman/Inkling-2-Small-abliterated"
REVISION = "e4853745aa9cb4587e8959d3c80b92e1bef99a4a"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"

# ---------------------------------------------------------------- http / safetensors

_hdr_cache = {}


def fetch(url, lo=None, hi=None):
    req = urllib.request.Request(url, headers={"User-Agent": "torad-w4a8-eval"})
    if lo is not None:
        req.add_header("Range", f"bytes={lo}-{hi - 1}")
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    if lo is not None and len(data) != hi - lo:
        raise IOError(f"short read {len(data)} != {hi - lo}")
    return data


def shard_header(shard):
    """Returns (tensor_dict, data_base) where data_base is the absolute file offset where the data region starts."""
    if shard in _hdr_cache:
        return _hdr_cache[shard]
    req = urllib.request.Request(BASE + shard, headers={"Range": "bytes=0-7", "User-Agent": "torad-w4a8-eval"})
    with urllib.request.urlopen(req, timeout=60) as r:
        head = r.read(8)
    if len(head) != 8:
        raise IOError(f"short header read for {shard}")
    n = struct.unpack("<Q", head)[0]
    meta = json.loads(fetch(BASE + shard, 8, 8 + n))
    meta.pop("__metadata__", None)
    _hdr_cache[shard] = (meta, 8 + n)
    return _hdr_cache[shard]


def tensor_span(index, shard_of, name):
    shard = shard_of[name]
    meta, base = shard_header(shard)
    entry = meta[name]
    return shard, base + entry["data_offsets"][0], base + entry["data_offsets"][1], entry["dtype"], entry["shape"]


def fetch_tensor(index, shard_of, name, expert=None, row0=None, row1=None):
    """Fetch a full tensor or an expert slice of a [experts, ...] packed tensor."""
    shard, lo, hi, dtype, shape = tensor_span(index, shard_of, name)
    if expert is None:
        raw = fetch(BASE + shard, lo, hi)
        return np.frombuffer(raw, dtype=_NP_DTYPE[dtype]).reshape(shape), dtype
    # slice one expert along dim 0
    rows = math.prod(shape[1:])
    itemsize = np.dtype(_NP_DTYPE[dtype]).itemsize
    e_lo = lo + expert * rows * itemsize
    e_hi = e_lo + rows * itemsize
    raw = fetch(BASE + shard, e_lo, e_hi)
    return np.frombuffer(raw, dtype=_NP_DTYPE[dtype]).reshape(shape[1:]), dtype


_NP_DTYPE = {"U8": np.uint8, "F32": "<f4", "F8_E4M3": np.uint8, "BF16": "<u2"}

# ---------------------------------------------------------------- dequant tables

def _e2m1_table():
    # E2M1FN: 1 sign, 2 exp (bias 1), 1 mantissa
    vals = []
    for bits in range(16):
        s = -1.0 if bits & 8 else 1.0
        e = (bits >> 1) & 3
        m = bits & 1
        if e == 0:
            v = m * 0.5
        else:
            v = (1 + 0.5 * m) * (2.0 ** (e - 1))
        vals.append(s * v)
    return np.array(vals, dtype=np.float32)


def _e4m3_table():
    # E4M3FN: 1 sign, 4 exp (bias 7), 3 mantissa, no inf
    vals = np.zeros(256, dtype=np.float32)
    for bits in range(256):
        s = -1.0 if bits & 0x80 else 1.0
        e = (bits >> 3) & 0xF
        m = bits & 0x7
        if e == 0:
            v = (m / 8.0) * 2.0**-6
        elif e == 0xF and m == 7:
            v = np.nan
        else:
            v = (1 + m / 8.0) * 2.0 ** (e - 7)
        vals[bits] = s * v
    return vals


_E2M1 = _e2m1_table()
_E4M3 = _e4m3_table()


def dequant_nvfp4(packed_u8, scales_u8, amax, denominator):
    """packed: [rows, cols_bytes], scales: [rows, cols//16] E4M3 bytes. -> f32 [rows, cols]"""
    rows, cb = packed_u8.shape
    block_scale = _E4M3[scales_u8]                      # [rows, cols//16]
    values = np.empty((rows, cb * 2), dtype=np.float32)
    values[:, 0::2] = _E2M1[packed_u8 & 15]
    values[:, 1::2] = _E2M1[packed_u8 >> 4]
    values = values.reshape(rows, cb * 2 // 16, 16) * block_scale[:, :, None]
    values = values.reshape(rows, cb * 2)
    return values * np.float32(amax / denominator)


def dequant_mxfp8(values_u8, scales_u8):
    """values: [rows, cols] E4M3 bytes, scales: [rows, cols//32] UE8M0 bytes. -> f32 [rows, cols]"""
    rows, cols = values_u8.shape
    v = _E4M3[values_u8].reshape(rows, cols // 32, 32)
    block_scale = np.ldexp(np.ones(scales_u8.shape, dtype=np.float32), scales_u8.astype(np.int32) - 127)
    return (v * block_scale[:, :, None]).reshape(rows, cols)


# ---------------------------------------------------------------- quant schemes

def dequant_g96(W):
    """asymmetric group-96 int4, uint4 levels, group min/max (G96-style)."""
    rows, cols = W.shape
    G = 96
    Wg = W[:, : cols // G * G].reshape(rows, cols // G, G)
    mn = Wg.min(axis=2, keepdims=True)
    mx = Wg.max(axis=2, keepdims=True)
    scale = (mx - mn) / 15.0
    scale = np.where(scale == 0, 1e-8, scale)
    q = np.clip(np.round((Wg - mn) / scale), 0, 15)
    dq = q * scale + mn
    out = W.copy()
    out[:, : cols // G * G] = dq.reshape(rows, cols // G * G)
    return out


def dequant_s4_pc(W):
    """per-output-channel symmetric int4, scale = absmax/7."""
    amax = np.abs(W).max(axis=1, keepdims=True)
    scale = np.where(amax == 0, 1e-8, amax / 7.0)
    q = np.clip(np.round(W / scale), -8, 7)
    return q * scale


def hadamard(n):
    H = np.ones((1, 1), dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(n)


_BLOCK_M_CACHE = {}

def hadamard_block_matrix(block=128, seed=20260606):
    """One 128x128 orthogonal mixing matrix M = H * diag(signs), shared by every block."""
    if block not in _BLOCK_M_CACHE:
        H = hadamard(block)
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=block).astype(np.float32)
        _BLOCK_M_CACHE[block] = (H * signs[None, :]).astype(np.float32)  # H @ diag(signs)
    return _BLOCK_M_CACHE[block]


def apply_rot(X):
    """X @ blockdiag(M, ..., M) on the last dim; X is [rows, cols]."""
    rows, cols = X.shape
    block = 128
    nb = cols // block
    M = hadamard_block_matrix(block)
    Xr = X.reshape(rows, nb, block)
    return np.einsum('rnc,cd->rnd', Xr, M).reshape(rows, cols)


def apply_rot_t(X):
    """X @ blockdiag(M, ..., M)^T on the last dim; X is [rows, cols]."""
    rows, cols = X.shape
    block = 128
    nb = cols // block
    M = hadamard_block_matrix(block)
    Mt = M.T.copy()
    Xr = X.reshape(rows, nb, block)
    return np.einsum('rnc,cd->rnd', Xr, Mt).reshape(rows, cols)


def rel_l2(W, What):
    num = np.linalg.norm((W - What).astype(np.float64))
    den = np.linalg.norm(W.astype(np.float64))
    return num / den


def eval_scheme(name, fn, W):
    t0 = time.time()
    What = fn(W)
    return {"scheme": name, "rel_l2": float(rel_l2(W, What)), "secs": round(time.time() - t0, 2)}


def _selfcheck():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((17, 256), dtype=np.float32)
    np.testing.assert_allclose(apply_rot_t(apply_rot(X)), X, rtol=1e-5, atol=1e-5)
    print("rotation roundtrip ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,16,32,40,47")
    ap.add_argument("--experts", default="0,1,2,137,255,383")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",")]
    experts = [int(x) for x in args.experts.split(",")]

    idx = json.load(open("/tmp/w4a8-index.json")) if os.path.exists("/tmp/w4a8-index.json") else None
    if idx is None:
        idx = json.loads(fetch(BASE + "model.safetensors.index.json"))
        with open("/tmp/w4a8-index.json", "wb") as f:
            f.write(json.dumps(idx).encode())
    shard_of = idx["weight_map"]

    results = []
    for L in layers:
        for kind, tn in (("w13", f"model.llm.layers.{L}.mlp.experts.w13_weight"),
                         ("w2",  f"model.llm.layers.{L}.mlp.experts.w2_weight")):
            scale_t = tn + "_scale"
            amax_t, den_t = tn + "_amax", tn + "_outer_scale_denominator"
            is_nvfp4 = (tn + "_amax") in shard_of
            if is_nvfp4:
                amax_all, _ = fetch_tensor(idx, shard_of, amax_t)     # [384] f32
                den_all, _ = fetch_tensor(idx, shard_of, den_t)        # [1] f32
                den = float(den_all.reshape(-1)[0])
            for e in experts:
                t0 = time.time()
                packed, _ = fetch_tensor(idx, shard_of, tn, expert=e)
                scales, _ = fetch_tensor(idx, shard_of, scale_t, expert=e)
                if is_nvfp4:
                    W = dequant_nvfp4(packed, scales, float(amax_all[e]), den)
                else:
                    W = dequant_mxfp8(packed, scales)
                fetch_s = time.time() - t0
                schemes = [
                    ("g96_asym_int4", dequant_g96),
                    ("pc_s4_int4", dequant_s4_pc),
                    ("h128+pc_s4_int4", lambda X: apply_rot_t(dequant_s4_pc(apply_rot(X)))),
                    ("h128+g96_int4", lambda X: apply_rot_t(dequant_g96(apply_rot(X)))),
                    ("pc_s8_int8", lambda X: np.clip(np.round(X / (np.abs(X).max(axis=1, keepdims=True) / 127.0)), -127, 127) * (np.abs(X).max(axis=1, keepdims=True) / 127.0)),
                ]
                for name, fn in schemes:
                    r = eval_scheme(name, fn, W)
                    r.update(layer=L, kind=kind, expert=e, shape=list(W.shape))
                    results.append(r)
                print(f"layer {L} {kind} expert {e}: shape {W.shape} (fetch {fetch_s:.1f}s) " +
                      " ".join(f"{r['scheme']}={r['rel_l2']:.4f}" for r in results[-len(schemes):]), flush=True)

    # aggregate
    import collections
    agg = collections.defaultdict(list)
    for r in results:
        agg[(r["kind"], r["scheme"])].append(r["rel_l2"])
    print()
    print(f"{'kind':>4}  {'scheme':<16} {'mean':>8} {'max':>8}  n")
    for (kind, scheme), vals in sorted(agg.items()):
        print(f"{kind:>4}  {scheme:<16} {np.mean(vals):8.4f} {np.max(vals):8.4f}  {len(vals)}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
