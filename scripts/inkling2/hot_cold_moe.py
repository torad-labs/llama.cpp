#!/usr/bin/env python3
"""Hot/Cold W3/W4 MoE packing for Inkling 2 Small.

Splits every middle (non-boundary) MoE layer's routed experts into a hot bank
(`e_hot` experts, W4) and a cold bank (`n_experts - e_hot` experts, W3) and folds
the resulting expert permutation into the router so there is zero runtime
indirection:

  * `blk.<il>.ffn_gate_up_exps.weight` / `blk.<il>.ffn_down_exps.weight`        -> hot, experts [0, e_hot)
  * `blk.<il>.ffn_gate_up_exps_cold.weight` / `blk.<il>.ffn_down_exps_cold.weight` -> cold, experts [e_hot, n_experts)
  * boundary layers (default 0, 1, 46, 47) keep one 384-expert tensor pair, W4.

`perm[i]` is the ORIGINAL expert index that lands at new position `i`; positions
[0, e_hot) are the hot bank, [e_hot, n_experts) the cold bank.

EP rank balancing: within each bank, experts are assigned to `ep_ranks`
contiguous rank chunks (e_hot // ep_ranks hot and e_cold // ep_ranks cold experts
per rank) by greedy least-loaded bin assignment (LPT with capacity), so each
rank's contiguous chunk carries a near-identical total route frequency.

The module never materializes a full f32 expert tensor: expert tensors are
permuted chunk-by-chunk (see `split_expert_chunks`), and the imatrix rewrite
reads/writes one tensor at a time.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

try:
    import gguf
    from gguf import GGUFReader, GGUFWriter
    from gguf.constants import GGUFValueType
except ImportError:  # pragma: no cover - gguf-py is always available in this repo
    GGUFReader = None
    GGUFWriter = None
    GGUFValueType = None

N_EXPERTS = 384
N_LAYERS = 48
DEFAULT_E_HOT = 64
DEFAULT_EP_RANKS = 4
DEFAULT_BOUNDARY_LAYERS = (0, 1, 46, 47)

_EXPERT_MATRIX_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_up_exps|ffn_down_exps)\.weight$")


# ---------------------------------------------------------------------------
# route counts
# ---------------------------------------------------------------------------

def load_expert_route_counts(imatrix_path=None, route_hist_path=None, n_layers=N_LAYERS,
                             n_experts=N_EXPERTS) -> dict[int, np.ndarray]:
    """Per-layer expert route counts as int64 arrays keyed by layer index.

    Source is either the route-hist JSON produced by route_histogram.py (per-layer
    `expert_hits.hits`) or the imatrix GGUF's `blk.<il>.ffn_gate_up_exps.weight.counts`
    (preferred when both are given; route_hist wins if explicitly passed).
    Raises ValueError when a layer is missing or the shape/dtype does not match.
    """
    if route_hist_path is not None:
        return _load_counts_route_hist(Path(route_hist_path), n_layers, n_experts)
    if imatrix_path is None:
        raise ValueError("load_expert_route_counts: pass imatrix_path or route_hist_path")
    return _load_counts_imatrix(Path(imatrix_path), n_layers, n_experts)


def _load_counts_route_hist(path: Path, n_layers: int, n_experts: int) -> dict[int, np.ndarray]:
    with open(path) as f:
        artifact = json.load(f)
    counts: dict[int, np.ndarray] = {}
    for row in artifact.get("per_layer", []):
        layer = int(row["layer"])
        if not 0 <= layer < n_layers:
            raise ValueError(f"route histogram {path}: layer {layer} out of range for n_layers={n_layers}")
        hits = (row.get("expert_hits") or {}).get("hits")
        if hits is None:
            raise ValueError(f"route histogram {path}: layer {layer} has no expert_hits; "
                             "per-layer route counts are required for the hot/cold split")
        arr = np.asarray(hits, dtype=np.int64).ravel()
        if arr.size != n_experts:
            raise ValueError(f"route histogram {path}: layer {layer} has {arr.size} expert hits, expected {n_experts}")
        if (arr < 0).any():
            raise ValueError(f"route histogram {path}: layer {layer} has negative hit counts")
        counts[layer] = arr
    missing = [il for il in range(n_layers) if il not in counts]
    if missing:
        raise ValueError(f"route histogram {path}: missing layers {missing}")
    return counts


def _load_counts_imatrix(path: Path, n_layers: int, n_experts: int) -> dict[int, np.ndarray]:
    if GGUFReader is None:
        raise ImportError("gguf package is required to read an imatrix")
    reader = GGUFReader(path)
    tensors = {t.name: t for t in reader.tensors}
    counts: dict[int, np.ndarray] = {}
    for il in range(n_layers):
        counts_name = f"blk.{il}.ffn_gate_up_exps.weight.counts"
        sums_name = f"blk.{il}.ffn_gate_up_exps.weight.in_sum2"
        counts_t = tensors.get(counts_name)
        sums_t = tensors.get(sums_name)
        if counts_t is None or sums_t is None:
            raise ValueError(f"imatrix {path}: missing {counts_name} or {sums_name}")
        if int(sums_t.shape[-1]) != n_experts:
            raise ValueError(f"imatrix {path}: {sums_name} has dims {tuple(sums_t.shape)}, expected last ggml dim == {n_experts}")
        counts_flat = np.asarray(counts_t.data, dtype=np.float64).ravel()
        if counts_flat.size != n_experts:
            raise ValueError(f"imatrix {path}: {counts_name} has {counts_flat.size} entries, expected {n_experts}")
        if (counts_flat < 0).any():
            raise ValueError(f"imatrix {path}: {counts_name} has negative counts")
        counts[il] = np.rint(counts_flat).astype(np.int64)
    return counts


# ---------------------------------------------------------------------------
# permutation planning
# ---------------------------------------------------------------------------

def _balanced_bins(items_desc, n_bins: int, bin_size: int):
    """Greedy least-loaded (LPT-with-capacity) assignment of (expert, count)
    pairs, sorted by descending count, into n_bins bins of exactly bin_size.
    Returns a list of n_bins lists of expert indices (insertion order)."""
    bins: list[list[int]] = [[] for _ in range(n_bins)]
    sums = [0.0] * n_bins
    for expert, count in items_desc:
        candidates = [i for i in range(n_bins) if len(bins[i]) < bin_size]
        target = min(candidates, key=lambda i: (sums[i], i))
        bins[target].append(int(expert))
        sums[target] += float(count)
    return bins


def plan_hot_cold_permutation(counts, e_hot: int = DEFAULT_E_HOT, ep_ranks: int = DEFAULT_EP_RANKS):
    """Plan the expert permutation for one layer.

    counts: 1-D array-like of per-expert route counts (int or float).
    Returns (perm, hot_coverage, rank_balance_ratio):
      perm: list of n_experts original indices; positions [0, e_hot) are hot,
            [e_hot, n_experts) cold. Within each bank, contiguous chunks of
            e_hot // ep_ranks (hot) and (n_experts - e_hot) // ep_ranks (cold)
            experts are balanced to near-equal total route frequency.
      hot_coverage: fraction of all routed tokens captured by the hot bank.
      rank_balance_ratio: max per-rank combined (hot chunk + cold chunk) count
            divided by the min; 1.0 is perfectly balanced, inf if any rank is empty.
    """
    counts = np.asarray(counts, dtype=np.float64).ravel()
    n = int(counts.shape[0])
    if not 0 < e_hot < n:
        raise ValueError(f"e_hot must be in (0, {n}), got {e_hot}")
    if ep_ranks < 1:
        raise ValueError(f"ep_ranks must be >= 1, got {ep_ranks}")
    n_cold = n - e_hot
    if e_hot % ep_ranks != 0 or n_cold % ep_ranks != 0:
        raise ValueError(f"e_hot ({e_hot}) and the cold bank ({n_cold}) must both divide evenly into {ep_ranks} EP ranks")

    order = np.argsort(-counts, kind="stable")
    hot_sel, cold_sel = order[:e_hot], order[e_hot:]

    hot_items = [(int(e), float(counts[e])) for e in hot_sel]
    cold_items = [(int(e), float(counts[e])) for e in cold_sel]
    hot_bins = _balanced_bins(hot_items, ep_ranks, e_hot // ep_ranks)
    cold_bins = _balanced_bins(cold_items, ep_ranks, n_cold // ep_ranks)

    perm = [e for b in hot_bins for e in b] + [e for b in cold_bins for e in b]
    assert len(perm) == n and sorted(perm) == list(range(n))

    total = float(counts.sum())
    hot_coverage = float(counts[perm[:e_hot]].sum() / total) if total > 0 else 0.0

    loads = [sum(counts[e] for e in hot_bins[r]) + sum(counts[e] for e in cold_bins[r]) for r in range(ep_ranks)]
    lo, hi = min(loads), max(loads)
    rank_balance_ratio = float(hi / lo) if lo > 0 else (1.0 if hi == 0 else float("inf"))
    return perm, hot_coverage, rank_balance_ratio


def permutation_digest(perms_by_layer: dict[int, list[int]], e_hot: int, boundary_layers, ep_ranks: int) -> str:
    """Deterministic sha256 over the full hot/cold plan (for GGUF metadata)."""
    doc = {
        "e_hot": int(e_hot),
        "ep_ranks": int(ep_ranks),
        "boundary_layers": sorted(int(b) for b in boundary_layers),
        "permutations": {str(int(il)): [int(e) for e in perm] for il, perm in sorted(perms_by_layer.items())},
    }
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# chunked expert-tensor permutation (never materializes the full f32 tensor)
# ---------------------------------------------------------------------------

def split_expert_chunks(chunks, perm, e_hot, n_experts=N_EXPERTS):
    """Split the chunk list of a per-expert-major LazyChunkedTensor into
    (hot_chunks, cold_chunks) in permuted order.

    chunks must be laid out expert-major: chunks[e*cpe:(e+1)*cpe] belong to
    expert e. Returns lists reordered so the hot list holds perm[0:e_hot]'s
    chunks and the cold list perm[e_hot:]'s.
    """
    cpe, remainder = divmod(len(chunks), n_experts)
    if remainder != 0:
        raise ValueError(f"expert tensor has {len(chunks)} chunks, not divisible by {n_experts} experts")
    hot = [c for e in perm[:e_hot] for c in chunks[e * cpe:(e + 1) * cpe]]
    cold = [c for e in perm[e_hot:] for c in chunks[e * cpe:(e + 1) * cpe]]
    return hot, cold


def permute_expert_axis(array: np.ndarray, perm) -> np.ndarray:
    """Permute the expert axis (axis 0) of an in-memory array."""
    if array.shape[0] != len(perm):
        raise ValueError(f"array has {array.shape[0]} experts on axis 0, perm has {len(perm)}")
    return np.ascontiguousarray(array[np.asarray(perm, dtype=np.int64)])


def _replace_info(info, *, shape, nbytes, tensor):
    from dataclasses import replace
    return replace(info, shape=tuple(int(d) for d in shape), nbytes=int(nbytes), tensor=tensor)


def _wrap_fwht64_chunk(chunk_fn):
    import fwht64_weights
    arr = chunk_fn()
    return np.ascontiguousarray(fwht64_weights.block_fwht64_last(arr, dtype=arr.dtype))


def _split_expert_tensor(info, perm, e_hot: int, n_experts: int, cold_fwht64: bool = False):
    """Split one expert tensor's TensorInfo into (hot, cold) TensorInfos."""
    from functools import partial
    t = info.tensor
    if t is None:
        raise ValueError("expert tensor has no backing data; cannot split")
    if len(info.shape) != 3 or int(info.shape[0]) != n_experts:
        raise ValueError(f"expected a 3-D expert TensorInfo of {n_experts} experts, got shape {info.shape}")
    hot_logical_shape = (e_hot, int(info.shape[1]), int(info.shape[2]))
    cold_logical_shape = (n_experts - e_hot, int(info.shape[1]), int(info.shape[2]))
    perm_arr = np.asarray(perm, dtype=np.int64)
    if isinstance(t, gguf.LazyChunkedTensor):
        if len(t.shape) != 3 or t.shape[0] != n_experts:
            raise ValueError(f"expected a 3-D expert tensor of {n_experts} experts, got shape {t.shape}")
        hot_chunks, cold_chunks = split_expert_chunks(t._chunks, perm, e_hot, n_experts)
        if cold_fwht64:
            cold_chunks = [partial(_wrap_fwht64_chunk, c) for c in cold_chunks]
        dtype = t.dtype if isinstance(t.dtype, np.dtype) else np.dtype(t.dtype)
        hot_t = gguf.LazyChunkedTensor(
            hot_chunks, (e_hot, t.shape[1], t.shape[2]), dtype, qtype=t._qtype, byteswap=t._byteswap
        )
        cold_t = gguf.LazyChunkedTensor(
            cold_chunks, (n_experts - e_hot, t.shape[1], t.shape[2]), dtype, qtype=t._qtype, byteswap=t._byteswap
        )
    else:
        if isinstance(t, gguf.LazyNumpyTensor):
            raise TypeError(
                "hot/cold expert bank splitting requires LazyChunkedTensor, not monolithic LazyNumpyTensor "
                "(materializing a full expert bank violates the host-memory budget)"
            )
        arr = np.asarray(t)
        if arr.ndim != 3 or arr.shape[0] != n_experts:
            raise ValueError(f"expected a 3-D expert tensor of {n_experts} experts, got shape {arr.shape}")
        if cold_fwht64 and not np.issubdtype(arr.dtype, np.floating):
            raise ValueError(f"cold_fwht64 requires floating-point expert weights, got {arr.dtype}")

        def _slice_expert(src, idx: int):
            return np.ascontiguousarray(src[idx:idx + 1])

        hot_chunks = [partial(_slice_expert, arr, int(e)) for e in perm_arr[:e_hot]]
        cold_chunks = [partial(_slice_expert, arr, int(e)) for e in perm_arr[e_hot:]]
        if cold_fwht64:
            cold_chunks = [partial(_wrap_fwht64_chunk, c) for c in cold_chunks]
        hot_t = gguf.LazyChunkedTensor(hot_chunks, (e_hot, arr.shape[1], arr.shape[2]), arr.dtype)
        cold_t = gguf.LazyChunkedTensor(cold_chunks, (n_experts - e_hot, arr.shape[1], arr.shape[2]), arr.dtype)
    hot_info = _replace_info(info, shape=hot_logical_shape, nbytes=hot_t.nbytes, tensor=hot_t)
    cold_info = _replace_info(info, shape=cold_logical_shape, nbytes=cold_t.nbytes, tensor=cold_t)
    return hot_info, cold_info


def _permute_rows_tensor(info, perm):
    """Permute the expert (leading) axis of a router weight/bias TensorInfo."""
    t = info.tensor
    if t is None:
        raise ValueError("router tensor has no backing data; cannot permute")
    if isinstance(t, gguf.LazyChunkedTensor):
        cpe, rem = divmod(len(t._chunks), len(perm))
        if rem:
            raise ValueError("router tensor chunk layout does not divide into per-expert chunks")
        chunks = [c for e in perm for c in t._chunks[e * cpe:(e + 1) * cpe]]
        new_t = gguf.LazyChunkedTensor(chunks, t.shape, t.dtype, qtype=t._qtype, byteswap=t._byteswap)
        return _replace_info(info, shape=info.shape, nbytes=new_t.nbytes, tensor=new_t)
    if isinstance(t, gguf.LazyNumpyTensor):
        t = gguf.LazyNumpyTensor.to_eager(t)
    arr = np.asarray(t)
    if arr.shape[0] != len(perm):
        raise ValueError(f"router tensor has {arr.shape[0]} leading rows, expected {len(perm)}")
    new_arr = np.ascontiguousarray(arr[np.asarray(perm, dtype=np.int64)])
    return _replace_info(info, shape=info.shape, nbytes=new_arr.nbytes, tensor=new_arr)


def apply_hot_cold_split(tensors: dict, perms_by_layer, e_hot: int, n_experts: int = N_EXPERTS,
                         cold_fwht64: bool = False) -> dict:
    """Split the MoE expert tensors of every permuted layer in a writer tensors dict.

    Replaces `blk.<il>.ffn_gate_up_exps.weight` / `blk.<il>.ffn_down_exps.weight`
    with their hot banks (same names) and adds `..._cold.weight` tensors, and
    permutes the router (`ffn_gate_inp.weight`) and `ffn_exp_probs_b.bias` rows
    by the same perm. Boundary layers are untouched. Mutates and returns `tensors`.
    """
    for il, perm in perms_by_layer.items():
        perm = list(perm)
        if len(perm) != n_experts:
            raise ValueError(f"layer {il}: perm has {len(perm)} entries, expected {n_experts}")
        for base in ("ffn_gate_up_exps", "ffn_down_exps"):
            name = f"blk.{il}.{base}.weight"
            info = tensors.get(name)
            if info is None:
                raise KeyError(f"model did not produce {name}; hot/cold split requires the packed expert tensor")
            hot_info, cold_info = _split_expert_tensor(info, perm, e_hot, n_experts, cold_fwht64=cold_fwht64)
            tensors[name] = hot_info
            tensors[f"blk.{il}.{base}_cold.weight"] = cold_info
        for name in (f"blk.{il}.ffn_gate_inp.weight", f"blk.{il}.exp_probs_b.bias"):
            info = tensors.get(name)
            if info is None:
                raise KeyError(f"model did not produce {name}; the router fold requires it")
            tensors[name] = _permute_rows_tensor(info, perm)
    return tensors


# ---------------------------------------------------------------------------
# permuted imatrix
# ---------------------------------------------------------------------------

def build_permuted_imatrix(imatrix_path, out_path, perms_by_layer, e_hot, boundary_layers,
                           n_layers=N_LAYERS, n_experts=N_EXPERTS, cold_fwht64: bool = False) -> Path:
    """Read `imatrix_path` and write a new imatrix to `out_path`.

    Middle layers (those in perms_by_layer) get their
    `.ffn_gate_up_exps.weight` / `.ffn_down_exps.weight` entries (.in_sum2,
    .in_sum, .counts) permuted by the layer's perm and split into the hot
    (`...exps.weight`, first e_hot experts) and cold (`...exps_cold.weight`,
    the rest) tensor entries. Everything else is copied verbatim. Middle-layer
    expert entries missing from the input are an error.
    """
    if GGUFReader is None or GGUFWriter is None:
        raise ImportError("gguf package is required")
    boundary = {int(b) for b in boundary_layers}
    perm_by_layer = {int(il): [int(e) for e in perm] for il, perm in perms_by_layer.items()}
    for il in perm_by_layer:
        if il in boundary:
            raise ValueError(f"layer {il} is in both boundary_layers and the permutation plan")
        if len(perm_by_layer[il]) != n_experts:
            raise ValueError(f"layer {il}: perm has {len(perm_by_layer[il])} entries, expected {n_experts}")

    reader = GGUFReader(imatrix_path)
    writer = GGUFWriter(Path(out_path), arch="imatrix", use_temp_file=True)
    _copy_imatrix_kv(reader, writer)

    seen: set[tuple[int, str]] = set()
    for tensor in reader.tensors:
        suffix = next((c for c in (".in_sum2", ".in_sum", ".counts") if tensor.name.endswith(c)), None)
        base = tensor.name[: -len(suffix)] if suffix else tensor.name
        m = _EXPERT_MATRIX_RE.match(base) if suffix else None
        il = int(m.group(1)) if m else -1
        if m and il in perm_by_layer:
            perm = np.asarray(perm_by_layer[il], dtype=np.int64)
            kind = m.group(2)
            arr = np.array(tensor.data)  # expert-major: leading axis is the expert axis
            cold_base = base[: -len(".weight")] + "_cold.weight"
            writer.add_tensor(f"{base}{suffix}", np.ascontiguousarray(arr[perm[:e_hot]]))
            cold_arr = np.ascontiguousarray(arr[perm[e_hot:]])
            if cold_fwht64 and suffix == ".in_sum2":
                import fwht64_weights
                cold_arr = np.ascontiguousarray(
                    fwht64_weights.rotate_imatrix_in_sum2_block64(cold_arr).astype(arr.dtype)
                )
            elif cold_fwht64 and suffix == ".in_sum":
                import fwht64_weights
                cold_arr = np.ascontiguousarray(
                    fwht64_weights.block_fwht64_last(cold_arr, dtype=arr.dtype)
                )
            writer.add_tensor(f"{cold_base}{suffix}", cold_arr)
            seen.add((il, kind))
        else:
            writer.add_tensor(tensor.name, np.ascontiguousarray(tensor.data))

    for il in perm_by_layer:
        for kind in ("ffn_gate_up_exps", "ffn_down_exps"):
            if (il, kind) not in seen:
                raise ValueError(f"imatrix {imatrix_path}: no expert entries for layer {il} ({kind}); "
                                 "the calibration must cover every middle layer")

    _write_imatrix(writer, out_path)
    return Path(out_path)


def _copy_imatrix_kv(reader: "GGUFReader", writer: "GGUFWriter") -> None:
    int_types = {GGUFValueType.UINT8, GGUFValueType.INT8, GGUFValueType.UINT16, GGUFValueType.INT16,
                 GGUFValueType.UINT32, GGUFValueType.INT32, GGUFValueType.UINT64, GGUFValueType.INT64}
    float_types = {GGUFValueType.FLOAT32, GGUFValueType.FLOAT64}
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        types = field.types
        if not types:
            continue
        vtype = types[0]
        value = field.contents()
        if value is None:
            continue
        if vtype == GGUFValueType.STRING:
            writer.add_key_value(key, str(value), vtype)
        elif vtype == GGUFValueType.BOOL:
            writer.add_key_value(key, bool(value), vtype)
        elif vtype in int_types:
            writer.add_key_value(key, int(value), vtype)
        elif vtype in float_types:
            writer.add_key_value(key, float(value), vtype)
        elif vtype == GGUFValueType.ARRAY:
            if len(value) == 0:
                continue  # GGUFWriter cannot emit empty arrays; nothing is lost
            sub = types[-1] if len(types) > 1 and types[-1] is not GGUFValueType.ARRAY else None
            writer.add_key_value(key, list(value), vtype, sub)
        # anything else: skip rather than corrupt the file


def _write_imatrix(writer, out_path) -> None:
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


# ---------------------------------------------------------------------------
# quantize presets
# ---------------------------------------------------------------------------

# Down-projection (and, per preset, gate_up) base types selected by --expert-down.
# Mirrors EXPERT_DOWN in pack.py: the q4_0/q4_1 paths use a q5_0/q5_1 type on
# layers 0-2, k-quant (default) pairs with q4_k/q5_k.
_BASE_TYPE = {"k-quant": "q4_k", "iq4_nl": "iq4_nl", "q4_0": "q4_0", "q4_1": "q4_1"}
_EARLY_TYPE = {"k-quant": "q5_k", "iq4_nl": "q5_0", "q4_0": "q5_0", "q4_1": "q5_1"}


def _down_type(expert_down: str, layer: int, preset: str) -> str:
    early = expert_down != "k-quant" or preset == "option-b"
    if early and layer <= 2:
        return _EARLY_TYPE[expert_down]
    return _BASE_TYPE[expert_down]


def hot_cold_tensor_overrides(preset: str, *, expert_down: str = "k-quant",
                              boundary_layers=DEFAULT_BOUNDARY_LAYERS,
                              n_layers: int = N_LAYERS) -> list[str]:
    """--tensor-type override arguments for one hot/cold preset.

    option-a (default): boundary + hot gate_up & down = base type (q4_k, or the
        --expert-down type), cold gate_up & down = q3_k.
    option-b:         boundary + hot gate_up = base type, ALL down = base type
        (q5_k on layers 0-2 for k-quant), cold gate_up = q3_k.
    option-c:         boundary + hot gate_up & down = base type, cold gate_up =
        iq3_xxs, cold down = q3_k.

    Down projections on layers 0-2 use the early (q5_*) type whenever
    --expert-down is not k-quant (mirroring EXPERT_DOWN), and always under
    option-b. Layers 0-2 belong to the boundary set by default (0 and 1) or are
    plain middle layers (2); the rule applies to both.
    """
    if preset not in HOT_COLD_PRESETS:
        raise ValueError(f"unknown hot/cold preset {preset!r}; expected one of {sorted(HOT_COLD_PRESETS)}")
    if expert_down not in _BASE_TYPE:
        raise ValueError(f"unknown expert_down {expert_down!r}; expected one of {sorted(_BASE_TYPE)}")
    boundary = {int(b) for b in boundary_layers}
    base = _BASE_TYPE[expert_down]
    out: list[str] = []
    for il in range(n_layers):
        is_boundary = il in boundary
        down = _down_type(expert_down, il, preset)
        out.append(f"blk\\.{il}\\.ffn_gate_up_exps\\.weight={base}")
        out.append(f"blk\\.{il}\\.ffn_down_exps\\.weight={down}")
        if is_boundary:
            continue
        if preset == "option-a":
            cold_gate, cold_down = "q3_k", "q3_k"
        elif preset == "option-b":
            cold_gate = "q3_k"
            cold_down = _EARLY_TYPE[expert_down] if il <= 2 else base
        else:  # option-c
            cold_gate, cold_down = "iq3_xxs", "q3_k"
        out.append(f"blk\\.{il}\\.ffn_gate_up_exps_cold\\.weight={cold_gate}")
        out.append(f"blk\\.{il}\\.ffn_down_exps_cold\\.weight={cold_down}")
    return out


HOT_COLD_PRESETS = ("option-a", "option-b", "option-c")


def parse_boundary_layers(raw: str) -> tuple[int, ...]:
    """Parse the --boundary-layers CLI value: comma-separated layer indices."""
    out = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx < 0:
            raise ValueError(f"boundary layer index must be >= 0, got {idx}")
        if idx not in out:
            out.append(idx)
    if not out:
        raise ValueError(f"--boundary-layers parsed to an empty set from {raw!r}")
    return tuple(sorted(out))
