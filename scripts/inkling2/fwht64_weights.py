"""Block-64 Sylvester Walsh-Hadamard rotation helpers for Hot/Cold W3/W4 Inkling 2 Small MoE.

Cold expert weights are rotated offline so the runtime can rotate activations with the
identical transform and keep the dot product invariant:

    (x @ H) @ (H @ W)^T == x @ W^T          (H symmetric, H @ H == I, H = S_64 / 8)

Block-64 matches the FWHT64 CUDA kernels (ggml/src/ggml-cuda/situ-fwht64.cu) and the TPU
reference (torad-tpu models/inkling2_small/kernels/moe_mixed_w3w4.py). D = 4608, I = 2304 and
TP4 I_loc = 576 are all multiples of 64, so the transform commutes with TP4 sharding.

Memory law (host): never materialize a full 384-expert f32 (let alone f64) tensor. Every
rotate function works one expert (or one row chunk) at a time; peak extra memory is one
(K, N) f64 expert (~340 MB at K=4608, N=9216) plus one row chunk.
"""

import numpy as np

W3_BLOCK_HADAMARD = 64
W3_INV_SQRT_64 = 0.125  # exact in f32 and f64 (2**-3)

GGUF_KEY_COLD_FWHT64 = "inkling2.moe.hot_cold.cold_fwht64"


def sylvester_h64(dtype=np.float64):
    """Exact 64x64 Sylvester Hadamard matrix scaled to be orthogonal: S_2n = [[S, S], [S, -S]], H = S / 8.

    Returns a (64, 64) array with entries exactly +/-0.125 in the requested dtype.
    """
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < W3_BLOCK_HADAMARD:
        h = np.block([[h, h], [h, -h]])
    return (h * W3_INV_SQRT_64).astype(dtype)


def block_fwht64_last(x, dtype=None, chunk_rows=256):
    """Apply H_64 block-diagonal along the last axis of x. Last dim must be a multiple of 64.

    Rows are processed in chunks of `chunk_rows` so a large (rows, K) input never materializes
    more than one float64 chunk. Output is allocated directly in the final storage dtype:
    `dtype` if given, else f64 for non-float inputs, else the input dtype.
    """
    a = np.asarray(x)
    k = a.shape[-1]
    if k % W3_BLOCK_HADAMARD != 0:
        raise ValueError(f"last dim must be a multiple of 64, got {k}")
    h = sylvester_h64(np.float64)
    if dtype is None:
        out_dtype = a.dtype if np.issubdtype(a.dtype, np.floating) else np.dtype(np.float64)
    else:
        out_dtype = np.dtype(dtype)
    nblk = k // W3_BLOCK_HADAMARD
    flat = a.reshape(-1, k)
    out = np.empty(flat.shape, dtype=out_dtype)
    for start in range(0, flat.shape[0], chunk_rows):
        stop = min(start + chunk_rows, flat.shape[0])
        blk = np.asarray(flat[start:stop], dtype=np.float64).reshape(-1, nblk, W3_BLOCK_HADAMARD)
        rot = np.einsum("ij,rnj->rni", h, blk).reshape(stop - start, k)
        out[start:stop] = rot.astype(out_dtype)
    return out.reshape(a.shape)


def rotate_expert_weights_block64(w, axis=None, dtype=None, chunk_rows=256):
    """Rotate cold expert weights along the contraction (K) axis by block-diagonal H_64.

    w: (E, K, N) expert array or a single (K, N) expert. NumPy arrays and torch tensors are
    accepted (torch tensors are rotated one K-chunk at a time on CPU in f64 and written back
    into a tensor of the input device/dtype). `axis` overrides the K axis (default: 0 for a
    2-D array, 1 for a 3-D array). The K extent must be a multiple of 64 (4608 for w_gu_cold,
    2304 for w_dn_cold, 576 for a TP4 shard).

    The rotation is exact: out = block_diag(H, ..., H) applied on the K axis. One expert and
    one K-row chunk at a time; neither input nor output is ever materialized in full f64.
    """
    step = max(W3_BLOCK_HADAMARD, ((int(chunk_rows) + W3_BLOCK_HADAMARD - 1) // W3_BLOCK_HADAMARD) * W3_BLOCK_HADAMARD)
    h = sylvester_h64(np.float64)

    if hasattr(w, "detach"):
        import torch
        wt = w.detach()
        squeeze = wt.ndim == 2
        if wt.ndim not in (2, 3):
            raise ValueError(f"expected (K, N) or (E, K, N), got shape {tuple(wt.shape)}")
        ax = axis if axis is not None else (0 if wt.ndim == 2 else 1)
        moved = torch.movedim(wt, ax, -2)
        if squeeze:
            moved = moved.unsqueeze(0)
        e_count, k, n = moved.shape
        if k % W3_BLOCK_HADAMARD != 0:
            raise ValueError(f"K must be a multiple of 64, got {k}")
        out_t = torch.empty_like(moved)
        for e in range(e_count):
            for s in range(0, k, step):
                stop = min(s + step, k)
                blk = moved[e, s:stop].to("cpu", torch.float64).numpy().reshape(-1, W3_BLOCK_HADAMARD, n)
                rot = np.einsum("ij,bjn->bin", h, blk).reshape(stop - s, n)
                out_t[e, s:stop] = torch.from_numpy(rot).to(device=wt.device, dtype=wt.dtype)
        return torch.movedim(out_t[0], -2, ax) if squeeze else torch.movedim(out_t, -2, ax)

    w_raw = np.asarray(w)
    squeeze = w_raw.ndim == 2
    if w_raw.ndim not in (2, 3):
        raise ValueError(f"expected (K, N) or (E, K, N), got shape {w_raw.shape}")
    ax = axis if axis is not None else (0 if w_raw.ndim == 2 else 1)
    moved = np.moveaxis(w_raw, ax, -2)  # zero-copy view (..., K, N)
    if squeeze:
        moved = moved[np.newaxis]
    e_count, k, n = moved.shape
    if k % W3_BLOCK_HADAMARD != 0:
        raise ValueError(f"K must be a multiple of 64, got {k}")

    if dtype is not None:
        out_dtype = np.dtype(dtype)
    elif np.issubdtype(w_raw.dtype, np.floating):
        out_dtype = w_raw.dtype
    else:
        out_dtype = np.dtype(np.float32)

    out = np.empty(moved.shape, dtype=out_dtype)
    for e in range(e_count):
        we = moved[e]
        for s in range(0, k, step):
            stop = min(s + step, k)
            blk = np.asarray(we[s:stop], dtype=np.float64).reshape(-1, W3_BLOCK_HADAMARD, n)
            out[e, s:stop] = np.einsum("ij,bjn->bin", h, blk).reshape(stop - s, n).astype(out_dtype)
    return np.moveaxis(out[0], -2, ax) if squeeze else np.moveaxis(out, -2, ax)


def rotate_imatrix_in_sum2_block64(in_sum2, hessian_blocks=None):
    """Rotate imatrix second moments into Block-64 Hadamard coordinates.

    Diagonal-only mode (hessian_blocks=None): `in_sum2` is llama.cpp's per-input-feature sum of
    squared activations (the diagonal of X^T X). The exact diagonal of H diag(s) H^T equals the
    64-feature block mean broadcast across the block, because every entry of H has
    |H_ij| = 1/8, so (H diag(s) H^T)[i,i] = sum_j H_ij^2 s_j = mean_64(s). The off-diagonal terms
    of the rotated Hessian are NOT recoverable from a diagonal imatrix; downstream consumers that
    need per-channel scales only should use this mode. Anything needing off-diagonal curvature
    must pass `hessian_blocks`.

    Full-Hessian mode (hessian_blocks given, `in_sum2` unused and may be None):
    `hessian_blocks` is (n_blocks, 64, 64) of per-block second moments X_b^T X_b (accumulated
    in the same pass that produced in_sum2). Returns H @ H_b @ H^T per block, the exact rotated
    block Hessian.

    in_sum2 may have any shape whose last dim is a multiple of 64. float64 out.
    """
    if hessian_blocks is not None:
        hb = np.asarray(hessian_blocks, dtype=np.float64)
        if hb.ndim != 3 or hb.shape[1:] != (W3_BLOCK_HADAMARD, W3_BLOCK_HADAMARD):
            raise ValueError(f"hessian_blocks must be (n_blocks, 64, 64), got {hb.shape}")
        h = sylvester_h64(np.float64)
        return np.einsum("ij,bjk,lk->bil", h, hb, h)  # H @ H_b @ H^T (H symmetric)

    s = np.asarray(in_sum2, dtype=np.float64)
    k = s.shape[-1]
    if k % W3_BLOCK_HADAMARD != 0:
        raise ValueError(f"last dim must be a multiple of 64, got {k}")
    nblk = k // W3_BLOCK_HADAMARD

    blk = s.reshape(*s.shape[:-1], nblk, W3_BLOCK_HADAMARD)
    mean = blk.mean(axis=-1, keepdims=True)
    return np.broadcast_to(mean, blk.shape).reshape(s.shape).copy()
