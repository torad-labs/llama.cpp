#!/usr/bin/env python3
"""Cross-layer CPTQ (quantized cross-layer error feedback) repair, closed form.

Pure NumPy/SciPy port of the TPU prototype in
`torad-tpu/models/inkling2_small/kernels/cptq_long_context.py`
(`compute_cptq_repair_operator_np` + the shard-local `w_dn` Gram machinery),
reworked to a streaming, chunked API that plugs into `pack.py`'s expert-slab
streaming without holding a full f32 copy of any expert weight in RAM.

Math (per layer, given a quantized-model input X_q and a reference-model input X_ref):

    H = X_q^T X_q / N        (float64, "H_qq")
    G = X_q^T X_ref / N      (float64, "G_qref")

    C = (H + lambda*I)^(-1) (G + lambda*I)      lambda = damp_rel * mean(diag(H))

    C_eff = I + delta,  delta = C - I,  capped so ||delta||_F / sqrt(D) <= max_delta_rms

Then every expert weight W of the layer is repaired on the *input* side before
quantization:  `W* = W @ C_eff^T` in numpy/GGML row-major layout (see
`apply_cptq_to_expert_chunk`), which equals `C_eff @ W` in the (in, out) matrix
convention used by the TPU prototype. When X_q == X_ref (H == G) the solve
returns C == I exactly and the layer is left untouched (delta == 0, never
clamped), reducing smoothly to the no-repair case.

SITU activation (Inkling 2, verified against `ggml-cpu/ops.cpp`
`ggml_situ_f32` and `ggml-cuda/unary.cuh:ggml_cuda_op_situ_single`, and matching
`models/inkling2_small/kernels/moe_w4a8.py:situ_activation` in the TPU tree):

    act  = beta * tanh(gate / beta) / (1 + exp(-gate))   == beta*tanh(gate/beta)*sigmoid(gate)
    up'  = lb * tanh(up / lb)            (if lb > 0)  else  up
    out  = act * up'

Note this is NOT `silu(beta*gate) * (up + lb)` — that form appears in neither
implementation. `beta` is `activation.situ_beta` (4.0 in Inkling 2 Small),
`lb` is `activation.situ_linear_beta` (25.0).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

__all__ = [
    "RunningGramAccumulator",
    "CPTQRepairResult",
    "compute_cptq_repair_operator",
    "apply_cptq_to_expert_chunk",
    "situ_activation",
    "compute_situ_intermediates",
    "SITU_BETA",
    "SITU_LINEAR_BETA",
]

# Inkling 2 Small activation constants (models/inkling2_small/spec.py:
# MLP_GATE_SOFTCAP / MLP_UP_SOFTCAP; served GGUF carries them as
# activation.situ_beta / activation.situ_linear_beta).
SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0

_TINY = 1e-12


# ---------------------------------------------------------------------------
# Streaming Gram accumulation
# ---------------------------------------------------------------------------

class RunningGramAccumulator:
    """Streaming float64 accumulator for ``H = X_q^T X_q / N`` and ``G = X_q^T X_ref / N``.

    Feed activation slabs with :meth:`update` (any number of chunks, any chunk
    size); read normalized Grams with :meth:`grams`; inspect rank/conditioning
    with :meth:`diagnostics`; persist and resume with :meth:`save` / :meth:`load`.

    All accumulation happens in float64; inputs are cast, never accumulated in
    lower precision. Thread-unsafe by design (one accumulator per layer per
    calibration worker).
    """

    FORMAT_VERSION = 1

    def __init__(self, dim: int):
        if not isinstance(dim, (int, np.integer)) or int(dim) <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        self.dim = int(dim)
        self._h_sum = np.zeros((self.dim, self.dim), dtype=np.float64)
        self._g_sum = np.zeros((self.dim, self.dim), dtype=np.float64)
        self._n = 0

    # -- accumulation ---------------------------------------------------------
    def update(self, x_q: np.ndarray, x_ref: np.ndarray) -> None:
        """Accumulate one chunk. ``x_q`` and ``x_ref`` are ``(n_rows, dim)``."""
        xq = np.asarray(x_q, dtype=np.float64)
        xr = np.asarray(x_ref, dtype=np.float64)
        if xq.shape != xr.shape:
            raise ValueError(f"x_q shape {xq.shape} != x_ref shape {xr.shape}")
        if xq.ndim != 2 or xq.shape[1] != self.dim:
            raise ValueError(f"expected (n_rows, {self.dim}) activations, got {xq.shape}")
        if not (np.isfinite(xq).all() and np.isfinite(xr).all()):
            raise ValueError("non-finite values in activation chunk")
        # rank-k update in float64; einsum keeps one temporary
        self._h_sum += xq.T @ xq
        self._g_sum += xq.T @ xr
        self._n += xq.shape[0]

    @property
    def n_samples(self) -> int:
        return self._n

    def grams(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(H, G)`` normalized by the sample count (float64 copies)."""
        if self._n == 0:
            raise ValueError("no samples accumulated")
        n = float(self._n)
        return self._h_sum / n, self._g_sum / n

    # -- diagnostics ---------------------------------------------------------
    def diagnostics(self) -> dict[str, Any]:
        """Rank and conditioning report for the accumulated H matrix.

        Uses the eigenvalues of the symmetrized H. `numerical_rank` counts
        eigenvalues above ``eps * max_dim * max_eigenvalue``; everything below
        is numerically null given float64 accumulation.
        """
        h, g = self.grams()
        h_sym = 0.5 * (h + h.T)
        eig = np.linalg.eigvalsh(h_sym)
        max_eig = float(eig[-1]) if eig.size else 0.0
        min_eig = float(eig[0]) if eig.size else 0.0
        tol = np.finfo(np.float64).eps * max(h.shape) * max(max_eig, 1e-30)
        rank = int((eig > tol).sum())
        cond = float(max_eig / min_eig) if min_eig > 0.0 else math.inf
        h_norm = float(np.linalg.norm(h_sym))
        drift = float(np.linalg.norm(h - g) / max(h_norm, _TINY))
        return {
            "dim": self.dim,
            "n_samples": self._n,
            "h_norm_fro": h_norm,
            "h_trace": float(np.trace(h_sym)),
            "eig_min": min_eig,
            "eig_max": max_eig,
            "condition_number": cond,
            "numerical_rank": rank,
            "is_psd": bool(min_eig >= -tol),
            "drift_rel_l2": drift,
        }

    # -- serialization --------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Write state to ``path`` as ``.npz`` (float64 arrays)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            format_version=np.int64(self.FORMAT_VERSION),
            dim=np.int64(self.dim),
            n_samples=np.int64(self._n),
            h_sum=self._h_sum,
            g_sum=self._g_sum,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "RunningGramAccumulator":
        path = Path(path)
        with np.load(path, allow_pickle=False) as z:
            missing = {"format_version", "dim", "n_samples", "h_sum", "g_sum"} - set(z.files)
            if missing:
                raise ValueError(f"{path}: missing keys {sorted(missing)}")
            version = int(z["format_version"])
            if version != cls.FORMAT_VERSION:
                raise ValueError(f"{path}: unsupported format_version {version}")
            dim = int(z["dim"])
            h = np.asarray(z["h_sum"], dtype=np.float64)
            g = np.asarray(z["g_sum"], dtype=np.float64)
            if h.shape != (dim, dim) or g.shape != (dim, dim):
                raise ValueError(f"{path}: Gram shape mismatch (dim={dim})")
            obj = cls(dim)
            obj._h_sum = h.copy()
            obj._g_sum = g.copy()
            obj._n = int(z["n_samples"])
            return obj

    def reset(self) -> None:
        self._h_sum[...] = 0.0
        self._g_sum[...] = 0.0
        self._n = 0

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"RunningGramAccumulator(dim={self.dim}, n_samples={self._n})"


# ---------------------------------------------------------------------------
# Closed-form repair operator
# ---------------------------------------------------------------------------

class CPTQRepairResult(NamedTuple):
    """Result of :func:`compute_cptq_repair_operator`.

    ``c_eff`` is the repaired operator in float64, shape ``(D, D)``.
    ``rel_delta_rms`` is ``||C_eff - I||_F / sqrt(D)`` after the trust-region cap.
    """

    c_eff: np.ndarray
    rel_delta_rms: float
    was_clamped: bool
    drift_rel_l2: float
    lambda_repair: float
    cos_drift: float


def compute_cptq_repair_operator(
    h_qq: np.ndarray,
    g_qref: np.ndarray,
    damp_rel: float = 0.01,
    max_delta_rms: float = 0.25,
) -> CPTQRepairResult:
    """Closed-form cross-layer CPTQ repair operator.

    Solves ``(H + lam*I) C = (G + lam*I)`` in float64 with a Cholesky solve
    (SPD), damping ``lam = damp_rel * mean(max(diag(H), 0))`` with a small
    absolute floor, escalating the damping by 4x up to 4 times if the Cholesky
    fails, and falling back to `lstsq`. Applies a trust-region cap on
    ``||C - I||_F / sqrt(D)``: when the cap binds, ``C_eff = I + scale*(C - I)``
    so the RMS delta never exceeds ``max_delta_rms`` (pass ``max_delta_rms <= 0``
    to disable the cap). When ``H == G`` the result is the exact identity.

    Parameters
    ----------
    h_qq : (D, D) symmetric Gram of quantized-model activations.
    g_qref : (D, D) cross Gram of quantized vs reference activations.
    damp_rel : relative damping (fraction of mean diagonal of H).
    max_delta_rms : trust-region cap on ``||C - I||_F / sqrt(D)``.
    """
    h = np.asarray(h_qq, dtype=np.float64)
    g = np.asarray(g_qref, dtype=np.float64)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError(f"h_qq must be square 2-D, got {h.shape}")
    if g.shape != h.shape:
        raise ValueError(f"g_qref shape {g.shape} != h_qq shape {h.shape}")
    d = h.shape[0]
    h = 0.5 * (h + h.T)

    eye = np.eye(d, dtype=np.float64)
    h_norm = float(np.linalg.norm(h))
    drift = float(np.linalg.norm(h - g) / max(h_norm, _TINY))

    if drift <= 1e-15:
        # Exact same input stream: C == I exactly, regardless of damping.
        return CPTQRepairResult(eye.copy(), 0.0, False, 0.0, 0.0, 1.0)

    mean_diag = float(np.mean(np.maximum(np.diag(h), 0.0)))
    lam = max(float(damp_rel) * max(mean_diag, 1e-8), 1e-12)

    c_raw = None
    lam_eff = lam
    for mult in (1.0, 4.0, 16.0, 64.0, 256.0):
        lam_eff = lam * mult
        try:
            # Cholesky here is the SPD check; the solve itself is done on the
            # damped matrix directly.
            np.linalg.cholesky(h + lam_eff * eye)
            c_raw = np.linalg.solve(h + lam_eff * eye, g + lam_eff * eye)
            break
        except np.linalg.LinAlgError:
            continue
    if c_raw is None:
        lam_eff = lam * 256.0
        c_raw, *_ = np.linalg.lstsq(h + lam_eff * eye, g + lam_eff * eye, rcond=None)

    delta = c_raw - eye
    rel = float(np.linalg.norm(delta) / np.sqrt(float(d)))
    was_clamped = False
    if max_delta_rms > 0.0 and rel > max_delta_rms:
        delta *= float(max_delta_rms) / rel
        rel = float(max_delta_rms)
        was_clamped = True
    c_eff = eye + delta

    cos_drift = float(np.trace(h.T @ g) / max(h_norm * float(np.linalg.norm(g)), _TINY))
    return CPTQRepairResult(c_eff, rel, was_clamped, drift, lam_eff, cos_drift)


# ---------------------------------------------------------------------------
# Applying the repair to expert weights
# ---------------------------------------------------------------------------

def apply_cptq_to_expert_chunk(
    w_chunk: np.ndarray,
    c_eff: np.ndarray,
    *,
    expert_chunk: int = 1,
    row_block: int = 1024,
    out_dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Apply the repair to a chunk of expert weights, streaming.

    Layout contract (matches GGUF/GGML on-disk order and ``GGUFReader``
    output): ``w_chunk`` has shape ``(..., out_dim, in_dim)`` where the *last*
    axis is the contiguous input dimension — i.e. GGML ``ne = [in_dim, out_dim, ...]``
    reversed into numpy C-order. For an expert slab of a gate/up tensor that is
    ``(n_experts_in_chunk, 2*n_ff, n_embd)``; for a down tensor,
    ``(n_experts_in_chunk, n_embd, n_ff)``.

    Computes ``W* = W @ C_eff.T`` per expert, which equals ``C_eff @ W`` in the
    ``(in_dim, out_dim)`` matrix convention used by the TPU prototype
    (``einsum('ij,ejn->ein', C, W)``). Rows are processed in ``row_block``
    blocks and experts in groups of ``expert_chunk`` so peak temporary memory
    stays at ``expert_chunk * row_block * in_dim`` float64 elements regardless
    of the full slab size. The result is returned in ``out_dtype`` (float32 by
    default); accumulation is always float64.
    """
    w = np.asarray(w_chunk)
    if w.ndim < 2:
        raise ValueError(f"w_chunk must have at least 2 dims, got shape {w.shape}")
    c = np.asarray(c_eff, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] != w.shape[-1]:
        raise ValueError(f"c_eff must be square ({w.shape[-1]}, {w.shape[-1]}), got {c.shape}")
    if expert_chunk < 1 or row_block < 1:
        raise ValueError("expert_chunk and row_block must be >= 1")

    out = np.empty(w.shape, dtype=out_dtype)
    c_t = np.ascontiguousarray(c.T)
    flat = w.reshape(-1, w.shape[-2], w.shape[-1])
    out_flat = out.reshape(-1, w.shape[-2], w.shape[-1])
    n_experts, n_out = flat.shape[0], flat.shape[1]

    for e0 in range(0, n_experts, expert_chunk):
        e1 = min(e0 + expert_chunk, n_experts)
        for r0 in range(0, n_out, row_block):
            r1 = min(r0 + row_block, n_out)
            block = flat[e0:e1, r0:r1, :].astype(np.float64)
            out_flat[e0:e1, r0:r1, :] = np.matmul(block, c_t).astype(out_dtype)
    return out


# ---------------------------------------------------------------------------
# SITU intermediates (shard-local w_dn Gram inputs)
# ---------------------------------------------------------------------------

def situ_activation(
    gate: np.ndarray,
    up: np.ndarray,
    beta: float = SITU_BETA,
    linear_beta: float = SITU_LINEAR_BETA,
) -> np.ndarray:
    """Exact Inkling 2 SITU: ``beta*tanh(g/beta)*sigmoid(g) * (lb*tanh(u/lb) if lb>0 else u)``.

    Matches ``ggml_situ_f32`` (ggml-cpu/ops.cpp) and ``ggml_cuda_op_situ_single``
    (ggml-cuda/unary.cuh): the gate side is ``beta*tanh(gate/beta)/(1+exp(-gate))``,
    the up side is ``lb*tanh(up/lb)`` when ``lb > 0`` else the identity. Computed in
    float64 when given float64 inputs.
    """
    g = np.asarray(gate, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    beta = float(beta)
    lb = float(linear_beta)
    act = beta * np.tanh(g / beta) / (1.0 + np.exp(-g))
    up_capped = lb * np.tanh(u / lb) if lb > 0.0 else u
    return act * up_capped


def compute_situ_intermediates(
    gate_up: np.ndarray,
    *,
    beta: float = SITU_BETA,
    linear_beta: float = SITU_LINEAR_BETA,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """SITU intermediates ``M`` from merged gate+up projections.

    ``gate_up`` is ``(..., 2*I)`` with the gate half in ``[..., :I]`` and the up
    half in ``[..., I:]`` — the layout GGML produces for ``ffn_gate_up_exps``
    (first ``n_ff`` rows are the gate, the next ``n_ff`` rows are the up
    projection). Returns float64 ``(..., I)``.

    If ``weights`` is given (one float per token, shape ``gate_up.shape[:-1]``),
    each output row is scaled by it. For the shard-local ``w_dn`` Gram pass,
    pass ``sqrt(sum of routed-weight^2)`` per token/expert, matching the TPU
    prototype's ``sqrt_w`` weighting.

    Callers holding TP4-packed outputs (128-column interleaved gate/up blocks)
    must de-interleave into plain gate|up halves first — see
    ``unpack_tp4_gu_to_situ_f32_jax`` in the TPU tree for the layout. This
    function assumes the plain layout.
    """
    gu = np.asarray(gate_up, dtype=np.float64)
    if gu.ndim < 1 or gu.shape[-1] % 2 != 0:
        raise ValueError(f"gate_up last dim must be even (gate|up halves), got {gu.shape}")
    half = gu.shape[-1] // 2
    out = situ_activation(gu[..., :half], gu[..., half:], beta, linear_beta)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != gu.shape[:-1]:
            raise ValueError(f"weights shape {w.shape} != row shape {gu.shape[:-1]}")
        out = out * w[..., None]
    return out
