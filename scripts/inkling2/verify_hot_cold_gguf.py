#!/usr/bin/env python3
"""Build and verify the tiny synthetic Inkling 2 GGUF pair used to prove the
hot/cold MoE expert split is a lossless repacking.

Writes two GGUF files from one seeded weight set:

  uniform.gguf   — all 8 experts per layer in `ffn_gate_up_exps` / `ffn_down_exps`
  hot_cold.gguf  — middle layers {1, 2} split into a hot bank
                   (`ffn_gate_up_exps` / `ffn_down_exps`, e_hot=4 experts) and a
                   cold bank (`ffn_gate_up_exps_cold` / `ffn_down_exps_cold`,
                   e_cold=4), with the expert permutation folded into
                   `blk.N.ffn_gate_inp.weight` and `blk.N.exp_probs_b.bias`;
                   boundary layers {0, 3} keep the uniform layout.
                   Carries `inkling2.moe.hot_cold.e_hot`,
                   `inkling2.moe.hot_cold.boundary_layers` (array<u32>) and
                   `inkling2.moe.hot_cold.permutation_sha256` (string).

Both files carry the identical non-expert tensors, so any behavioral difference
is caused by the split. The built-in check re-derives the full MoE block for a
fixed batch of token embeddings in float64 and asserts the two files agree to
< 1e-5 (in practice they agree to ~1e-16): same routing decisions, same expert
outputs, same weighted sums.

With ``--llama-bin PATH`` it additionally runs the given llama binary on both
files with the same prompt/args and asserts byte-identical stdout. That mode is
for after the C++ hot/cold loader lands; until then the binary is expected to
reject or ignore the cold tensors and this check reports SKIP (exit 3).

Usage:
  verify_hot_cold_gguf.py [--out-dir DIR] [--keep] [--seed N]
                          [--llama-bin PATH [--prompt TEXT] [--n-predict N]]

Exit codes: 0 ok, 1 numerical/equivalence failure, 2 usage/IO error,
3 llama-bin check requested but the binary could not run the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

if "NO_LOCAL_GGUF" not in __import__("os").environ:
    sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter  # noqa: E402

# Tiny model constants (the real Inkling 2 Small is 48L / D=4608 / I=2304 / E=384).
N_LAYER = 4
N_EMBD = 128
N_HEAD = 2
N_HEAD_KV = 1
N_HEAD_DIM = N_EMBD // N_HEAD          # 64
N_FF_EXP = 64
N_EXPERT = 8
N_EXPERT_USED = 2
VOCAB_UNPADDED = 32
VOCAB_PADDED = VOCAB_UNPADDED + 2      # inkling2 pads the vocab by 2
N_CTX = 256
N_SWA = 32
N_REL = 4
N_REL_EXTENT = 16
N_CONV = 4                             # shortconv l_cache
BOUNDARY_LAYERS = (0, 3)
MIDDLE_LAYERS = tuple(l for l in range(N_LAYER) if l not in BOUNDARY_LAYERS)
E_HOT = 4
E_COLD = N_EXPERT - E_HOT
SWA_PATTERN = (True, False, True, False)   # layers 0, 2 SWA (attn_norm); 1, 3 full (per-head norms)
EP_RANKS = 4

# SITU activation constants of the real model (spec MLP_GATE_SOFTCAP/MLP_UP_SOFTCAP)
SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0
EXPERT_WEIGHTS_SCALE = 8.0


# ---------------------------------------------------------------------------
# weight generation
# ---------------------------------------------------------------------------

def _randn(rng: np.random.Generator, *shape: int, std: float = 0.02) -> np.ndarray:
    return rng.normal(0.0, std, size=shape).astype(np.float32)


def _norm_w(rng: np.random.Generator, n: int) -> np.ndarray:
    return (1.0 + 0.05 * rng.standard_normal(n)).astype(np.float32)


def build_uniform_tensors(seed: int) -> dict[str, np.ndarray]:
    """All tensors for the uniform model. numpy shapes are reversed GGML ne."""
    rng = np.random.default_rng(seed)
    t: dict[str, np.ndarray] = {}

    t["token_embd.weight"] = _randn(rng, VOCAB_PADDED, N_EMBD)
    t["token_embd_norm.weight"] = _norm_w(rng, N_EMBD)
    t["output.weight"] = _randn(rng, VOCAB_PADDED, N_EMBD)
    t["output_norm.weight"] = _norm_w(rng, N_EMBD)
    t["output_res_query.weight"] = _randn(rng, N_EMBD)

    for il in range(N_LAYER):
        p = f"blk.{il}."
        n_extent = N_SWA if SWA_PATTERN[il] else N_REL_EXTENT
        t[p + "attn_q.weight"] = _randn(rng, N_EMBD, N_EMBD)
        t[p + "attn_k.weight"] = _randn(rng, N_HEAD_KV * N_HEAD_DIM, N_EMBD)
        t[p + "attn_v.weight"] = _randn(rng, N_HEAD_KV * N_HEAD_DIM, N_EMBD)
        t[p + "attn_output.weight"] = _randn(rng, N_EMBD, N_EMBD)
        t[p + "attn_gate.weight"] = _randn(rng, N_EMBD, N_EMBD)
        t[p + "attn_q_clip.weight"] = (1.0 + 0.1 * rng.standard_normal((N_HEAD, N_HEAD_DIM))).astype(np.float32)
        t[p + "attn_sink_proj.weight"] = _randn(rng, N_HEAD, N_EMBD)
        t[p + "attn_rel.weight"] = _randn(rng, N_REL * N_HEAD, N_EMBD)
        t[p + "attn_rel_bias.weight"] = _randn(rng, n_extent, N_REL, std=0.01)
        t[p + "attn_rel_clip.weight"] = (1.0 + 0.1 * rng.standard_normal((N_HEAD, N_REL))).astype(np.float32)
        t[p + "attn_k_conv.weight"] = _randn(rng, N_HEAD_KV * N_HEAD_DIM, N_CONV)
        t[p + "attn_v_conv.weight"] = _randn(rng, N_HEAD_KV * N_HEAD_DIM, N_CONV)
        t[p + "attn_post_conv.weight"] = _randn(rng, N_EMBD, N_CONV)
        t[p + "ffn_post_conv.weight"] = _randn(rng, N_EMBD, N_CONV)
        if SWA_PATTERN[il]:
            t[p + "attn_norm.weight"] = _norm_w(rng, N_EMBD)
        else:
            t[p + "attn_q_inp_norm.weight"] = _norm_w(rng, N_EMBD)
            t[p + "attn_k_inp_norm.weight"] = _norm_w(rng, N_EMBD)
            t[p + "attn_v_inp_norm.weight"] = _norm_w(rng, N_EMBD)
            t[p + "attn_k_conv_proj.weight"] = _randn(rng, N_CONV * N_HEAD_KV, N_EMBD)
            t[p + "attn_v_conv_proj.weight"] = _randn(rng, N_CONV * N_HEAD_KV, N_EMBD)
        if il > 0:
            n_res = 1 if SWA_PATTERN[il] else 3
            t[p + "attn_res_query.weight"] = _randn(rng, n_res, N_EMBD)
        t[p + "ffn_res_query.weight"] = _randn(rng, N_EMBD)
        t[p + "ffn_norm.weight"] = _norm_w(rng, N_EMBD)
        t[p + "ffn_gate_inp.weight"] = _randn(rng, N_EXPERT, N_EMBD)
        t[p + "exp_probs_b.bias"] = rng.normal(0.0, 1.0, size=N_EXPERT).astype(np.float32)
        t[p + "ffn_gate_up_exps.weight"] = _randn(rng, N_EXPERT, 2 * N_FF_EXP, N_EMBD)
        t[p + "ffn_down_exps.weight"] = _randn(rng, N_EXPERT, N_EMBD, N_FF_EXP)
    return t


def split_hot_cold(
    tensors: dict[str, np.ndarray],
    perms: dict[int, np.ndarray],
    e_hot: int = E_HOT,
    cold_fwht64: bool = False,
) -> dict[str, np.ndarray]:
    """Return a new tensor dict with the middle layers hot/cold-split.

    ``perms[il]`` maps new position -> original expert index. Hot experts land in
    ``[:e_hot]``; the rest go to the cold bank. Router weight rows and bias are
    stored in permuted order so a global expert id is just the row index.
    When ``cold_fwht64`` is true, cold expert weights are rotated along their last
    (contraction K) axis by H_64 = S_64 / 8.
    """
    out = dict(tensors)
    for il in MIDDLE_LAYERS:
        perm = perms[il]
        p = f"blk.{il}."
        gu = out.pop(p + "ffn_gate_up_exps.weight")
        dn = out.pop(p + "ffn_down_exps.weight")
        gate_inp = out[p + "ffn_gate_inp.weight"]
        bias = out[p + "exp_probs_b.bias"]
        out[p + "ffn_gate_inp.weight"] = np.ascontiguousarray(gate_inp[perm])
        out[p + "exp_probs_b.bias"] = np.ascontiguousarray(bias[perm])
        gu_cold = np.ascontiguousarray(gu[perm[e_hot:]])
        dn_cold = np.ascontiguousarray(dn[perm[e_hot:]])
        if cold_fwht64:
            import fwht64_weights
            gu_cold = np.ascontiguousarray(fwht64_weights.block_fwht64_last(gu_cold, dtype=np.float32))
            dn_cold = np.ascontiguousarray(fwht64_weights.block_fwht64_last(dn_cold, dtype=np.float32))
        out[p + "ffn_gate_up_exps.weight"] = np.ascontiguousarray(gu[perm[:e_hot]])
        out[p + "ffn_gate_up_exps_cold.weight"] = gu_cold
        out[p + "ffn_down_exps.weight"] = np.ascontiguousarray(dn[perm[:e_hot]])
        out[p + "ffn_down_exps_cold.weight"] = dn_cold
    return out


def permutation_digest(perms_by_layer: dict[int, list[int]], e_hot: int,
                       boundary_layers, ep_ranks: int = EP_RANKS) -> str:
    """sha256 of the canonical JSON plan, same scheme as the pack tooling
    (`scripts/inkling2/hot_cold_moe.py::permutation_digest`)."""
    doc = {
        "e_hot": int(e_hot),
        "ep_ranks": int(ep_ranks),
        "boundary_layers": sorted(int(b) for b in boundary_layers),
        "permutations": {str(int(il)): [int(e) for e in perm] for il, perm in sorted(perms_by_layer.items())},
    }
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# GGUF writing
# ---------------------------------------------------------------------------

def _add_common_metadata(w: GGUFWriter) -> None:
    w.add_context_length(N_CTX)
    w.add_embedding_length(N_EMBD)
    w.add_features_length(N_EMBD)
    w.add_block_count(N_LAYER)
    w.add_leading_dense_block_count(1)
    w.add_vocab_size(VOCAB_PADDED)
    w.add_vocab_size_unpadded(VOCAB_UNPADDED)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(N_HEAD_DIM)
    w.add_value_length(N_HEAD_DIM)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_sliding_window(N_SWA)
    w.add_sliding_window_pattern(list(SWA_PATTERN))
    w.add_relative_length(N_REL)
    w.add_relative_extent(N_REL_EXTENT)
    w.add_qk_clip(0.25)
    w.add_relative_clip(0.1)
    w.add_log_scale_floor(4)
    w.add_log_scale_alpha(0.1)
    w.add_attn_res_block_size(2)
    w.add_shortconv_l_cache(N_CONV)
    w.add_expert_feed_forward_length([N_FF_EXP] * N_LAYER)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_EXPERT_USED)
    w.add_activation_situ_beta(SITU_BETA)
    w.add_activation_situ_linear_beta(SITU_LINEAR_BETA)
    w.add_expert_weights_scale(EXPERT_WEIGHTS_SCALE)
    w.add_final_logit_softcapping(30.0)
    w.add_feed_forward_length(N_EMBD)  # dense FFN unused by inkling2; harmless
    w.add_tokenizer_model("test")
    w.add_token_list([f"tok_{i}" for i in range(VOCAB_UNPADDED)])
    w.add_token_scores([0.0] * VOCAB_UNPADDED)


_F32_SUFFIXES = (
    "_norm.weight",
    "_clip.weight",
    "_conv.weight",
    "_res_query.weight",
    "attn_rel_bias.weight",
    ".bias",
)


def _tensor_storage_dtype(name: str):
    if any(name.endswith(s) for s in _F32_SUFFIXES):
        return np.float32
    return np.float16


def write_gguf(path: Path, tensors: dict[str, np.ndarray], *, hot_cold: bool,
               perms: dict[int, np.ndarray] | None = None, cold_fwht64: bool = False) -> None:
    writer = GGUFWriter(path, arch="inkling2")
    writer.add_name("inkling2-tiny-hotcold-fixture" if hot_cold else "inkling2-tiny-uniform-fixture")
    _add_common_metadata(writer)
    if hot_cold:
        assert perms is not None
        perm_lists = {int(il): [int(e) for e in p] for il, p in perms.items()}
        writer.add_uint32("inkling2.moe.hot_cold.e_hot", E_HOT)
        writer.add_key_value("inkling2.moe.hot_cold.boundary_layers",
                             list(BOUNDARY_LAYERS), gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
        writer.add_key_value("inkling2.moe.hot_cold.permutation_sha256",
                             permutation_digest(perm_lists, E_HOT, BOUNDARY_LAYERS),
                             gguf.GGUFValueType.STRING)
        if cold_fwht64:
            writer.add_bool("inkling2.moe.hot_cold.cold_fwht64", True)
    for name, tensor in sorted(tensors.items()):
        writer.add_tensor(name, np.ascontiguousarray(tensor.astype(_tensor_storage_dtype(name))))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def build_fixture(out_dir: Path, seed: int = 20261206, cold_fwht64: bool = False) -> dict:
    """Build uniform.gguf and hot_cold.gguf into ``out_dir``; return artifact info."""
    out_dir.mkdir(parents=True, exist_ok=True)
    uniform = build_uniform_tensors(seed)
    rng = np.random.default_rng(seed ^ 0x5EED)
    perms = {il: rng.permutation(N_EXPERT) for il in MIDDLE_LAYERS}
    hot_cold = split_hot_cold(uniform, perms, cold_fwht64=cold_fwht64)

    uniform_path = out_dir / "uniform.gguf"
    hot_cold_path = out_dir / ("hot_cold_fwht64.gguf" if cold_fwht64 else "hot_cold.gguf")
    write_gguf(uniform_path, uniform, hot_cold=False)
    write_gguf(hot_cold_path, hot_cold, hot_cold=True, perms=perms, cold_fwht64=cold_fwht64)
    return {
        "uniform": uniform_path,
        "hot_cold": hot_cold_path,
        "perms": {int(k): [int(e) for e in v] for k, v in perms.items()},
        "cold_fwht64": cold_fwht64,
    }


# ---------------------------------------------------------------------------
# pure-python numerical verification
# ---------------------------------------------------------------------------

def _load_tensors(path: Path) -> dict[str, np.ndarray]:
    reader = GGUFReader(str(path))
    out: dict[str, np.ndarray] = {}
    for t in reader.tensors:
        arr = np.asarray(t.data)
        expected = _tensor_storage_dtype(t.name)
        if arr.dtype != expected:
            raise AssertionError(f"{path.name}: tensor {t.name} is {arr.dtype}, expected {expected}")
        out[t.name] = arr.astype(np.float64)
    return out


def _load_metadata(path: Path) -> dict[str, object]:
    reader = GGUFReader(str(path))
    meta: dict[str, object] = {}
    for key, field in reader.fields.items():
        if key.startswith("GGUF."):
            continue
        meta[key] = field.contents()
    return meta


def _expert_weight(tensors: dict[str, np.ndarray], layer: int, kind: str, expert: int,
                   e_hot: int, split: bool) -> np.ndarray:
    """Return expert ``expert`` (global/permuted id) weights for ``kind`` in (out, in) numpy order."""
    base = f"blk.{layer}.ffn_{kind}.weight"
    cold = f"blk.{layer}.ffn_{kind}_cold.weight"
    if split and layer in MIDDLE_LAYERS:
        if expert < e_hot:
            return np.ascontiguousarray(tensors[base][expert])
        return np.ascontiguousarray(tensors[cold][expert - e_hot])
    return np.ascontiguousarray(tensors[base][expert])


def _moe_layer_forward(tensors: dict[str, np.ndarray], layer: int, x: np.ndarray,
                       e_hot: int, split: bool, cold_fwht64: bool = False) -> tuple[np.ndarray, dict]:
    """Reference MoE forward for one layer, float64. Returns (output, diagnostics)."""
    n_tokens = x.shape[0]
    gate_inp = tensors[f"blk.{layer}.ffn_gate_inp.weight"]      # (E, D)
    bias = tensors[f"blk.{layer}.exp_probs_b.bias"]             # (E,)
    logits = x @ gate_inp.T                                      # (T, E)
    probs = 1.0 / (1.0 + np.exp(-logits))
    selection = probs + bias[None, :]
    top = np.argsort(-selection, axis=1)[:, :N_EXPERT_USED]      # (T, 2)
    w = np.take_along_axis(probs, top, axis=1)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-20)
    w = w * EXPERT_WEIGHTS_SCALE

    x_rot = None
    if split and cold_fwht64:
        import fwht64_weights
        x_rot = fwht64_weights.block_fwht64_last(x, dtype=np.float64)

    out = np.zeros((n_tokens, N_EMBD), dtype=np.float64)
    for slot in range(N_EXPERT_USED):
        e_ids = top[:, slot]
        for tok in range(n_tokens):
            e = int(e_ids[tok])
            is_cold = split and e >= e_hot
            gu = _expert_weight(tensors, layer, "gate_up_exps", e, e_hot, split)  # (2I, D)
            dn = _expert_weight(tensors, layer, "down_exps", e, e_hot, split)     # (D, I)
            xt = x_rot[tok] if (is_cold and cold_fwht64) else x[tok]
            h = gu @ xt
            half = h.shape[0] // 2
            g_gate, g_up = h[:half], h[half:]
            act = SITU_BETA * np.tanh(g_gate / SITU_BETA) / (1.0 + np.exp(-g_gate))
            up = SITU_LINEAR_BETA * np.tanh(g_up / SITU_LINEAR_BETA)
            mid = act * up
            if is_cold and cold_fwht64:
                import fwht64_weights
                mid = fwht64_weights.block_fwht64_last(mid, dtype=np.float64)
            out[tok] += w[tok, slot] * (dn @ mid)
    diag = {"top_ids": top, "weights": w, "logits": logits}
    return out, diag


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def recover_permutation(uni: dict[str, np.ndarray], hc: dict[str, np.ndarray], layer: int,
                        e_hot: int = E_HOT, cold_fwht64: bool = False) -> list[int]:
    """Permutation mapping stored slot -> original expert, from the weights themselves.

    Hot/cold splits are byte-identical copies of the uniform experts (F16
    round-trip is exact; when cold_fwht64 is true, un-rotate cold slots by H_64
    before comparing), so each stored slot matches exactly one uniform expert.
    """
    perm: list[int] = []
    for slot in range(N_EXPERT):
        if slot < e_hot:
            wu = hc[f"blk.{layer}.ffn_gate_up_exps.weight"][slot]
            wd = hc[f"blk.{layer}.ffn_down_exps.weight"][slot]
        else:
            wu = hc[f"blk.{layer}.ffn_gate_up_exps_cold.weight"][slot - e_hot]
            wd = hc[f"blk.{layer}.ffn_down_exps_cold.weight"][slot - e_hot]
            if cold_fwht64:
                import fwht64_weights
                wu = fwht64_weights.block_fwht64_last(wu, dtype=np.float64)
                wd = fwht64_weights.block_fwht64_last(wd, dtype=np.float64)
        best, best_d = None, np.inf
        for e in range(N_EXPERT):
            d_gu = float(np.abs(wu - uni[f"blk.{layer}.ffn_gate_up_exps.weight"][e]).max())
            d_dn = float(np.abs(wd - uni[f"blk.{layer}.ffn_down_exps.weight"][e]).max())
            d = max(d_gu, d_dn)
            if d < best_d:
                best, best_d = e, d
        tol = 5e-3 if cold_fwht64 else 1e-3
        _check(best_d < tol, f"layer {layer} slot {slot}: no matching uniform expert (best diff {best_d})")
        perm.append(int(best))
    _check(sorted(perm) == list(range(N_EXPERT)), f"layer {layer}: recovered permutation is not a bijection: {perm}")
    return perm


def verify_pair(uniform_path: Path, hot_cold_path: Path, *, seed: int, n_tokens: int = 16,
                verbose: bool = True) -> dict:
    """Equivalence check of the two GGUFs. Raises AssertionError on any mismatch."""
    uni = _load_tensors(uniform_path)
    hc = _load_tensors(hot_cold_path)
    meta = _load_metadata(hot_cold_path)
    meta_u = _load_metadata(uniform_path)

    # --- structural checks ---------------------------------------------------
    for il in range(N_LAYER):
        hot_shape = uni[f"blk.{il}.ffn_gate_up_exps.weight"].shape
        _check(hot_shape == (N_EXPERT, 2 * N_FF_EXP, N_EMBD),
               f"uniform layer {il} gate_up shape {hot_shape}")
        dn_shape = uni[f"blk.{il}.ffn_down_exps.weight"].shape
        _check(dn_shape == (N_EXPERT, N_EMBD, N_FF_EXP),
               f"uniform layer {il} down shape {dn_shape}")

    for il in MIDDLE_LAYERS:
        _check(hc[f"blk.{il}.ffn_gate_up_exps.weight"].shape == (E_HOT, 2 * N_FF_EXP, N_EMBD),
               f"hot_cold layer {il} hot gate_up shape {hc[f'blk.{il}.ffn_gate_up_exps.weight'].shape}")
        _check(hc[f"blk.{il}.ffn_gate_up_exps_cold.weight"].shape == (E_COLD, 2 * N_FF_EXP, N_EMBD),
               "cold gate_up shape mismatch")
        _check(hc[f"blk.{il}.ffn_down_exps.weight"].shape == (E_HOT, N_EMBD, N_FF_EXP),
               "hot down shape mismatch")
        _check(hc[f"blk.{il}.ffn_down_exps_cold.weight"].shape == (E_COLD, N_EMBD, N_FF_EXP),
               "cold down shape mismatch")
    for il in BOUNDARY_LAYERS:
        _check(hc[f"blk.{il}.ffn_gate_up_exps.weight"].shape == (N_EXPERT, 2 * N_FF_EXP, N_EMBD),
               f"boundary layer {il} must keep all {N_EXPERT} experts in the main tensor")
        _check(f"blk.{il}.ffn_gate_up_exps_cold.weight" not in hc,
               f"boundary layer {il} must not have a cold tensor")

    # --- metadata checks -----------------------------------------------------
    _check(meta.get("inkling2.moe.hot_cold.e_hot") == E_HOT,
           f"e_hot metadata {meta.get('inkling2.moe.hot_cold.e_hot')!r} != {E_HOT}")
    _check(list(meta.get("inkling2.moe.hot_cold.boundary_layers") or []) == list(BOUNDARY_LAYERS),
           f"boundary_layers metadata {meta.get('inkling2.moe.hot_cold.boundary_layers')!r}")
    digest = meta.get("inkling2.moe.hot_cold.permutation_sha256")
    _check(isinstance(digest, str) and len(digest) == 64,
           f"permutation_sha256 missing/invalid: {digest!r}")
    for key in ("inkling2.moe.hot_cold.e_hot", "inkling2.moe.hot_cold.boundary_layers",
                "inkling2.moe.hot_cold.permutation_sha256"):
        _check(key not in meta_u, f"uniform.gguf must not carry {key}")

    cold_fwht64 = bool(meta.get("inkling2.moe.hot_cold.cold_fwht64", False))
    # --- recover the permutation from the weights and check the digest ------
    perms = {il: recover_permutation(uni, hc, il, cold_fwht64=cold_fwht64) for il in MIDDLE_LAYERS}
    expected_digest = permutation_digest(perms, E_HOT, BOUNDARY_LAYERS)
    _check(digest == expected_digest,
           f"permutation_sha256 mismatch: metadata {digest} != recomputed {expected_digest}")

    # --- numerical MoE equivalence -------------------------------------------
    rng = np.random.default_rng(seed + 777)
    x = rng.standard_normal((n_tokens, N_EMBD)).astype(np.float64)
    max_out_diff = 0.0
    max_weight_diff = 0.0
    for layer in range(N_LAYER):
        split = layer in MIDDLE_LAYERS
        out_u, diag_u = _moe_layer_forward(uni, layer, x, E_HOT, False)
        out_h, diag_h = _moe_layer_forward(hc, layer, x, E_HOT, split, cold_fwht64=cold_fwht64)
        if split:
            perm = np.asarray(perms[layer])
            mapped = perm[diag_h["top_ids"]]
            _check(np.array_equal(diag_u["top_ids"], mapped),
                   f"layer {layer}: top-{N_EXPERT_USED} expert selection differs after routing-permutation fold")
        else:
            _check(np.array_equal(diag_u["top_ids"], diag_h["top_ids"]),
                   f"layer {layer}: top-{N_EXPERT_USED} expert selection differs")
        max_weight_diff = max(max_weight_diff, float(np.abs(diag_u["weights"] - diag_h["weights"]).max()))
        d = float(np.abs(out_u - out_h).max())
        max_out_diff = max(max_out_diff, d)
        if verbose:
            print(f"layer {layer}: max|out_uniform - out_hot_cold| = {d:.3e}")

    _check(max_weight_diff < 1e-5, f"router weights diverge: {max_weight_diff}")
    out_tol = 2e-3 if cold_fwht64 else 1e-5  # rotated weights undergo one F16 round
    _check(max_out_diff < out_tol, f"MoE outputs diverge: {max_out_diff}")

    return {
        "max_weight_diff": max_weight_diff,
        "max_out_diff": max_out_diff,
        "layers": N_LAYER,
        "n_tokens": n_tokens,
    }


# ---------------------------------------------------------------------------
# llama binary equivalence (post-merge check)
# ---------------------------------------------------------------------------

def run_llama_bin(llama_bin: str, gguf_path: Path, prompt: str, n_predict: int,
                  extra_args: list[str] | None = None):
    import subprocess

    cmd = [llama_bin, "-m", str(gguf_path), "-p", prompt, "-n", str(n_predict),
           "-no-cnv", "--temp", "0", "--top-k", "1", "--no-display-prompt", *(extra_args or [])]
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"failed to run {llama_bin}: {exc}"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
        return None, f"{llama_bin} exited {proc.returncode}: {' | '.join(tail)}"
    return proc.stdout, None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="directory for the two GGUFs (default: a fresh temp dir)")
    ap.add_argument("--keep", action="store_true", help="keep both GGUFs (implies --out-dir is kept)")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--n-tokens", type=int, default=16)
    ap.add_argument("--llama-bin", type=str, default=None,
                    help="llama-completion/llama-perplexity-style binary; runs both GGUFs and diffs stdout")
    ap.add_argument("--llama-arg", action="append", default=[],
                    help="extra flag forwarded to --llama-bin (repeatable, e.g. --llama-arg=-ngl --llama-arg=0)")
    ap.add_argument("--cold-fwht64", action="store_true",
                    help="rotate cold expert weights with Block-64 Sylvester FWHT and set cold_fwht64 metadata")
    ap.add_argument("--prompt", type=str, default="tok_0 tok_1 tok_2 tok_3 tok_4 tok_5 tok_6 tok_7")
    ap.add_argument("--n-predict", type=int, default=16)
    args = ap.parse_args(argv)

    tmp = None
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_dir = args.out_dir
    else:
        tmp = tempfile.TemporaryDirectory(prefix="hot_cold_gguf_")
        out_dir = Path(tmp.name)

    try:
        built = build_fixture(out_dir, seed=args.seed, cold_fwht64=args.cold_fwht64)
        print(f"wrote {built['uniform']}")
        print(f"wrote {built['hot_cold']}")
        result = verify_pair(built["uniform"], built["hot_cold"], seed=args.seed,
                             n_tokens=args.n_tokens)
        print(f"pure-Python MoE check: OK  (max|dout|={result['max_out_diff']:.3e}, "
              f"max|dweights|={result['max_weight_diff']:.3e}, layers={result['layers']})")

        if args.llama_bin:
            out_u, err_u = run_llama_bin(args.llama_bin, built["uniform"], args.prompt, args.n_predict, args.llama_arg)
            out_h, err_h = run_llama_bin(args.llama_bin, built["hot_cold"], args.prompt, args.n_predict, args.llama_arg)
            if out_u is None or out_h is None:
                print(f"llama-bin check SKIPPED: {err_u or err_h}", file=sys.stderr)
                print("(expected until the hot/cold C++ branches merge)", file=sys.stderr)
                return 3
            if out_u != out_h:
                print("llama-bin check FAILED: outputs differ between uniform.gguf and hot_cold.gguf",
                      file=sys.stderr)
                return 1
            print("llama-bin check: OK (byte-identical stdout)")

        print("PASS")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        if tmp is not None and not args.keep:
            tmp.cleanup()


if __name__ == "__main__":
    sys.exit(main())
