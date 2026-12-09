# KV-cache mean-centering

`--kv-mean-center` is an optional, opt-in feature that subtracts a fixed, precomputed
per-(kv-head, channel) bias from the K and V vectors at the moment they are written into the KV
cache, in order to improve quantization fidelity for `GGML_TYPE_Q4_0` caches.

This is currently scoped to `GGML_TYPE_Q4_0` only.

## The idea

`GGML_TYPE_Q4_0` is a symmetric (zero-point-free) block quantizer: each block is represented as
`value ~= scale * q`, where `q` is a signed low-bit integer and there is no bias/zero-point term.
If a given (kv-head, channel) position's real K activations have a nonzero mean across tokens,
symmetric quantization wastes some of its dynamic range encoding that constant bias, which
increases quantization error for that channel.

The fix: measure a per-(kv-head, channel) bias `k_bar` ahead of time (see
[Calibration](#calibration) below), and subtract it from the K vector for every token, right
before `Q4_0` quantization happens as part of writing it into the cache. Nothing else in
attention needs to change.

### Why this is safe (softmax-invariance)

For a fixed query row `q` attending over cached keys `k_0 ... k_n` (all in one layer/head), if
every cached key is centered by the same `k_bar` before being quantized and stored, the true dot
product decomposes as:

```
q . k_i = q . (k_i - k_bar) + q . k_bar = q . k_i_stored + q . k_bar
```

The `q . k_bar` term does not depend on `i` (the key's position) -- it is added identically to
every logit in that query's row. Softmax is invariant to a constant additive shift applied to
every logit in the same row (`softmax(x + c) == softmax(x)`), so the attention weights, and
therefore the rest of the model's output, are unaffected. This means the technique is exactly
correctness-preserving in infinite precision, and in practice the only observable difference is
ordinary floating point rounding (see `tests/test-kv-mean-center.cpp`, which checks this directly
against an unquantized F32 K cache). This is also why it is a zero decode-time-cost win: one
subtract at the point of cache write, nothing else changes.

The actual benefit is purely on quantization fidelity: centering the residual around zero before
`Q4_0`'s symmetric quantizer reduces per-channel quantization error for channels that have a real,
consistent activation bias. Quantifying that improvement on a production-scale model (e.g. via a
logit-KLD comparison against an uncentered `Q4_0` baseline) is a natural follow-up; this repo does
not ship a measured number for a specific trained model.

## The V side: subtract at write, add back after attention

V cannot lean on softmax-invariance (the attention weights do not shift when V changes), so the
V bias is handled in two steps:

1. `cpy_v()` subtracts `v_bar` from every V vector right before it is written into the cache
   (same point where the K bias is subtracted).
2. The attention output is bias-free by construction (`P * (V - v_bar) = P*V - v_bar`, because
   each row of P sums to 1), so the per-query-head bias `v_bar` is added back right after
   `build_attn_mha()` — before the V-scale multiply (`build_attn_scale_kv_output`) and before the
   Hadamard V-rotation un-rotation, both of which leave the bias in the same units it was
   measured in. The add-back is a broadcast add of a `[n_embd_head_v * n_head, 1]` tensor,
   expanded from the kv-head bias with the usual GQA mapping (query head `h` reads kv head
   `h / (n_head / n_head_kv)`).

In exact arithmetic the two steps cancel exactly, so V-centering costs one extra broadcast add per
layer and zero fidelity. In practice the only residual is the change in quantization error of the
stored V, which is the point. Like the K side, this is orthogonal to the optional Hadamard V
rotation: the subtraction happens after the rotation (the rotation is applied to `v_cur` before
`cpy_v()`), so the bias is measured in the rotated basis and recorded as such
(`kv_mean_center.v_rot`).

Caveats:

- MLA architectures (V is a latent view of K, `n_embd_head_v_mla_impl != 0`) are not supported and
  the V part of the bias file is silently skipped — the K part still loads.
- Attention sinks (a learned sink logit that is not part of any V vector) break the row-sum-to-1
  argument: with probability `p_sink` on the sink, the realized output is off by `p_sink * v_bar`.
  This is the same class of approximation the K side makes under sinks, and is ignored for the
  same reason (it is small, and no in-repo model uses sinks yet). If a sinks model shows up,
  measure before relying on V-centering.

## Usage

1. Generate a bias file with `tools/kv-mean-center` (see its
   [README](../tools/kv-mean-center/README.md) for details):

   ```
   ./llama-kv-mean-center -m model.gguf -f calibration-data.txt -o kv-mean-center.gguf
   ```

2. Load it at inference time, together with a `Q4_0` K cache:

   ```
   ./llama-cli -m model.gguf -ctk q4_0 --kv-mean-center kv-mean-center.gguf -p "..."
   ```

`--kv-mean-center` requires `--cache-type-k q4_0` (and, when the bias file carries V tensors,
`--cache-type-v q4_0` as well). If a cache type is anything else, context creation fails with a
clear error rather than silently doing nothing, matching this codebase's existing convention for
other cache-type-gated options (e.g. quantized V cache requiring flash attention). A K-only bias
file on a non-Q4_0 V cache loads fine: the V type is checked only when the file actually carries
V tensors.

## Bias file format

The bias file is a small GGUF file with one F32 1-D tensor per layer and cache kind that has a
bias, named `kv_bar.blk.<il>.k` / `kv_bar.blk.<il>.v`, each holding
`n_embd_head_{k,v}(il) * n_head_kv(il)` values laid out as `[n_embd_head, n_head_kv]`
(channel-fastest). This matches the in-memory layout of the cache tensor at the point it is
written into the cache, so the file can be loaded directly as a small broadcastable bias tensor
per layer. A layer may carry one, both or neither; a file with no V tensors loads as K-only.
For the V add-back, the loader additionally builds a `[n_embd_head_v * n_head, 1]` per layer by
repeating each kv-head bias across its query heads.

The file records the calibration basis for each kind separately: `kv_mean_center.k_rot` and
`kv_mean_center.v_rot` (both booleans). A V bias measured with a different rotation state than the
serving configuration is rejected at load time, exactly like the K bias.

## Calibration

`tools/kv-mean-center` computes the biases by running a plain text calibration corpus through the
model and averaging the K and V tensors right before they would be written into the cache (via the
`k_cache_in` / `v_cache_in` tags added to `llm_graph_context::build_attn()`, read through the same
backend scheduler eval-callback mechanism `llama-imatrix` uses to capture activations). See
[tools/kv-mean-center/README.md](../tools/kv-mean-center/README.md) for usage.

## Scope and limitations

- Only `GGML_TYPE_Q4_0` is supported; other K cache types are rejected. Generalizing the mechanism
  to other quantization types is future work.
- Every standard-attention KV cache layout is supported: the plain cache, the base/SWA pair of
  sliding-window models, and the attention sub-cache of hybrid (recurrent + attention) models,
  with or without SWA. Recurrent-only and MLA/DSA memory types are not.
- The calibration hook (`k_cache_in` / `v_cache_in`) is currently wired into the standard
  dense/GQA attention path and the iSWA (sliding-window + full) path. MLA and other specialized
  attention variants are not covered yet; V tensors for those models are ignored at load time.
- The bias lives in the basis the calibration run's K cache used. With this fork's optional
  Hadamard K rotation (automatic for quantized K caches whose head dimension is a multiple of 64,
  unless `LLAMA_ATTN_ROT_DISABLE=1`), that means: calibrate with the same `--cache-type-k` and
  rotation settings you serve with, e.g. `-ctk q4_0` for the common case. Applying a bias in the
  wrong basis remains exactly safe for attention logits (the invariance argument above is
  basis-independent) but measurably degrades quantization quality instead of improving it, so the
  calibration tool records its basis in the file (`kv_mean_center.k_rot`) and the loader rejects
  a mismatch. In the matching basis the two features compose; see tools/kv-mean-center/README.md
  for measured numbers.
