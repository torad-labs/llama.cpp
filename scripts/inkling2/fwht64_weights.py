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
    more than one chunk of rotated copy. Output dtype: `dtype` if given, else f64 for non-float
    inputs, else the input dtype.
    """
    a = np.asarray(x)
    k = a.shape[-1]
    if k % W3_BLOCK_HADAMARD != 0:
        raise ValueError(f"last dim must be a multiple of 64, got {k}")
    h = sylvester_h64(np.float64)
    if dtype is None:
        dtype = a.dtype if np.issubdtype(a.dtype, np.floating) else np.float64
    nblk = k // W3_BLOCK_HADAMARD
    flat = a.reshape(-1, k)
    out = np.empty(flat.shape, dtype=np.float64)
    for start in range(0, flat.shape[0], chunk_rows):
        stop = min(start + chunk_rows, flat.shape[0])
        blk = flat[start:stop].astype(np.float64).reshape(-1, nblk, W3_BLOCK_HADAMARD)
        out[start:stop] = np.einsum("ij,rnj->rni", h, blk).reshape(stop - start, k)
    return out.reshape(a.shape).astype(dtype)


def rotate_expert_weights_block64(w, axis=None, dtype=None, chunk_rows=256):
    """Rotate cold expert weights along the contraction (K) axis by block-diagonal H_64.

    w: (E, K, N) expert array or a single (K, N) expert. NumPy arrays and torch tensors are
    accepted (torch tensors are rotated on CPU in f64 and moved back to the input device/dtype).
    `axis` overrides the K axis (default: 0 for a 2-D array, 1 for a 3-D array). The K extent
    must be a multiple of 64 (4608 for w_gu_cold, 2304 for w_dn_cold, 576 for a TP4 shard).

    The rotation is exact: out = block_diag(H, ..., H) applied on the K axis. One expert at a
    time, one K-row chunk at a time; the full 384-expert tensor is never materialized in f32/f64.
    """
    is_torch = hasattr(w, "detach")
    if is_torch:
        import torch
        w_np = w.detach().to("cpu", torch.float64).numpy()
    else:
        w_np = np.asarray(w, dtype=np.float64)

    squeeze = w_np.ndim == 2
    if w_np.ndim not in (2, 3):
        raise ValueError(f"expected (K, N) or (E, K, N), got shape {w_np.shape}")
    ax = axis if axis is not None else (0 if w_np.ndim == 2 else 1)
    moved = np.moveaxis(w_np, ax, -2)  # (..., K, N), K second-to-last
    if moved.ndim == 2:
        moved = moved[np.newaxis]
    e_count, k, n = moved.shape
    if k % W3_BLOCK_HADAMARD != 0:
        raise ValueError(f"K must be a multiple of 64, got {k}")

    h = sylvester_h64(np.float64)
    out = np.empty_like(moved)
    for e in range(e_count):
        we = moved[e]  # (K, N) f64
        for s in range(0, k, chunk_rows):
            blk = we[s:s + chunk_rows].reshape(-1, W3_BLOCK_HADAMARD, n)  # (cb, 64, N)
            out[e, s:s + chunk_rows] = np.einsum("ij,bjn->bin", h, blk).reshape(-1, n)
    if squeeze:
        out = np.moveaxis(out[0], -2, ax)
    else:
        out = np.moveaxis(out, -2, ax)
    if is_torch:
        import torch
        final = out if dtype is None else out.astype(np.dtype(dtype))
        return torch.from_numpy(np.ascontiguousarray(final)).to(device=w.device, dtype=w.dtype)
    if dtype is not None:
        return out.astype(dtype)
    if np.issubdtype(w.dtype, np.floating):
        return out.astype(w.dtype)
    return out.astype(np.float32)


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
