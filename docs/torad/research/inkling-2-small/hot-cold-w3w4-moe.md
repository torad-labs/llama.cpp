# Hot/Cold W3/W4 MoE for Inkling 2 Small

Hot/Cold split of the routed experts: a route-frequency hot tier quantized at
Q4_K (W4) and a cold tail at Q3_K (W3, or IQ3_XXS), folded into a permuted
router so the running model has zero indirection. Boundary layers stay at base
precision. This document is the contract between the pack tooling
(`scripts/inkling2/hot_cold_moe.py`, sibling worktree), the backend loader
(`src/llama-model.cpp`, `src/llama-graph.cpp`, `GGML_OP_MOE_EXPERT_BANKS`), and
this worktree's verifier (`scripts/inkling2/verify_hot_cold_gguf.py`) plus the
CPTQ repair math (`scripts/inkling2/cptq_repair.py`).

Status: pack tooling, backend op and verifier are landing in parallel branches.
Nothing here is served yet; the served model today is `Q3_K_M`
(283,538,490,336 B, 3.82 bpw, doc 13).

## 1. What is split, and what is not

- **Middle layers** (all MoE layers except the boundary set): the 384 routed
  experts are permuted so positions `[0, e_hot)` are the hot tier and
  `[e_hot, 384)` the cold tier. e_hot = 64 in the production pack (EP4-clean:
  64 hot = 16/rank, 320 cold = 80/rank).
- **Boundary layers** `{0, 1, 46, 47}` in the production pack
  (`DEFAULT_BOUNDARY_LAYERS` in `hot_cold_moe.py`) stay on the uniform base
  type. They see the raw embedding stream and the pre-head residual, the two
  most quantization-sensitive sites in the stack. The synthetic verifier uses
  `{0, 3}` for a 4-layer model; the boundary set is a pack parameter, not an
  architecture constant.
- **Dense/shared tensors** (attention, norms, embeddings, output head,
  short-convs) are untouched.
- The expert permutation is folded into `ffn_gate_inp.weight` (row permute) and
  `exp_probs_b.bias` (entry permute). The router emits *permuted* ids directly;
  no runtime remap table exists anywhere. A top-k pick of stored positions is
  the same physical expert set as before the split, and the same SITU/down path
  produces bitwise-identical outputs (F16 inputs, F16 copies of the weights).

## 2. GGUF tensor contract

Middle layer `i` (production, per middle layer):

| tensor | ggML ne | numpy layout on write | dtype (option-a) |
|---|---|---|---|
| `blk.N.ffn_gate_up_exps.weight` (hot) | `[n_embd, 2*n_ff_exp, e_hot]` | `(e_hot, 2*n_ff_exp, n_embd)` | Q4_K |
| `blk.N.ffn_gate_up_exps_cold.weight` (cold) | `[n_embd, 2*n_ff_exp, e_cold]` | `(e_cold, 2*n_ff_exp, n_embd)` | Q3_K |
| `blk.N.ffn_down_exps.weight` (hot) | `[n_ff_exp, n_embd, e_hot]` | `(e_hot, n_embd, n_ff_exp)` | Q4_K |
| `blk.N.ffn_down_exps_cold.weight` (cold) | `[n_ff_exp, n_embd, e_cold]` | `(e_cold, n_embd, n_ff_exp)` | Q3_K |
| `blk.N.ffn_gate_inp.weight` | `[n_embd, n_expert]` | `(n_expert, n_embd)` | per-tensor (BF16/F16 in fixture) |
| `blk.N.exp_probs_b.bias` | `[n_expert]` | `(n_expert,)` | as served |

Boundary layers keep the stock two tensors with all 384 experts:
`ffn_gate_up_exps.weight` `[n_embd, 2*n_ff_exp, 384]`, `ffn_down_exps.weight`
`[n_ff_exp, n_embd, 384]`.

New metadata keys (absent from uniform packs; readers must tolerate absence):

| key | type | meaning |
|---|---|---|
| `inkling2.moe.hot_cold.e_hot` | u32 | experts in the hot bank per middle layer |
| `inkling2.moe.hot_cold.boundary_layers` | array<u32> | layers exempted from the split |
| `inkling2.moe.hot_cold.permutation_sha256` | string | sha256 of the canonical JSON plan `{"e_hot", "ep_ranks", "boundary_layers", "permutations": {layer: [perm]}}` — identical bytes to `permutation_digest()` in `hot_cold_moe.py`; verifier recomputes it from the weights themselves |

Router fold rule: if `perm[j] = e` (new position `j` holds original expert `e`),
then stored router row `j` = original row `e`, and stored bias entry `j` =
original entry `e`. Gate/up rows `[j]` and down slices `[j]` are the same
expert's slices. Banks are contiguous: hot = positions `[0, e_hot)`, cold =
`[e_hot, 384)`.

The verifier (`scripts/inkling2/verify_hot_cold_gguf.py`) builds both files
from one seed, proves byte-identical MoE outputs (F64 math, asserts < 1e-5,
observed 0.0), recovers each middle-layer permutation from the weights alone,
and checks the sha256 and the bank shapes. It writes a tiny
(`n_layer=4, n_embd=128, n_ff_exp=64, n_expert=8, n_expert_used=2`) Inkling 2
GGUF that the C++ loader accepts once the hot/cold tensors are registered;
until then `--llama-bin` reports SKIP(exit 3).

## 3. EP4 rank-balanced permutation

Goal: each of 4 ranks holds a contiguous slice of the hot bank and a contiguous
slice of the cold bank, with near-equal routed mass per rank — otherwise the
rank holding the heavy hot experts becomes the layer's critical path.

Per layer, given per-expert route counts `c[0..383]`:

1. `hot = argsort(-c)[:64]`, `cold = rest`.
2. Assign hot experts to 4 bins of exactly 16 by greedy least-loaded bin
   assignment (LPT with capacity), cold experts to 4 bins of exactly 80 the
   same way.
3. Permutation = `hot_bin0 ++ hot_bin1 ++ hot_bin2 ++ hot_bin3 ++
   cold_bin0 ++ ... ++ cold_bin3`. Rank r owns
   `[r*16, (r+1)*16)` hot and `[64 + r*80, 64 + (r+1)*80)` cold — contiguous in
   both banks, so per-rank byte ranges are single runs (the backend's
   `meta_expert_bank_ranges` copies one run per bank).
4. Report `rank_balance_ratio = max_rank(load) / min_rank(load)` where load
   includes both banks; 1.0 is perfect. The pack prints it per layer; the
   acceptance bar for the pack is ≤ 1.05 on routed-mass (not expert count).

Inkling 2 Small has **no cross-layer expert correlation** (doc 21 §1), so each
layer gets its own permutation; nothing is shared across layers.

## 4. Size and bandwidth math

Constants: 48 layers, D = 4608, I = 2304, E = 384/layer, expert =
2·(D·2I + I·D) = 31,850,496 params/expert/layer (12.23 G params/layer MoE).
Block sizes: Q3_K 110 B/256w (3.4375 bpw), IQ3_XXS 98 B/256w (3.0625 bpw),
Q4_K 144 B/256w (4.5 bpw), Q5_K 176 B/256w (5.5 bpw). Boundary = 4 layers.

**MoE-bank bytes (all 48 layers):**

| variant | bytes | GiB |
|---|---|---|
| all Q3_K (W3 everywhere) | 252.3 GB | 234.9 |
| **Option A** — hot Q4_K + cold Q3_K, boundary Q4_K | 270.7 GB | 252.1 |
| **Option B** — hot Q4_K, cold gate_up Q3_K, down all Q4_K (Q5_K on layers ≤ 2), boundary Q4_K | 292.0 GB | 272.0 |
| **Option C** — hot Q4_K, cold gate_up IQ3_XXS, cold down Q3_K, boundary Q4_K | 256.7 GB | 239.0 |
| all Q4_K (W4 everywhere) | 330.2 GB | 307.6 |
| served Q3_K_M pack (incl. ~29.1 GiB non-MoE) | 283.5 GB | 264.1 (3.82 bpw) |

Non-MoE ≈ 29.1 GiB (derived: served pack minus all-Q3_K MoE). Option totals
with non-MoE: A ≈ 281 GiB, B ≈ 301 GiB, C ≈ 268 GiB vs served 264 GiB — the
hot tier costs roughly what the served pack spends on its above-Q3_K outliers,
and buys MoE-heavy quality where the router actually fires.

**Per-token active bytes (top-8 of 384, all 48 layers, weights only):**

| routed hot mass | effective bpw | GB/token |
|---|---|---|
| uniform (16.7%) | 3.61 | 5.53 |
| 50% | 3.97 | 6.07 |
| 65% | 4.13 | 6.31 |
| 80% | 4.29 | 6.55 |
| served Q3_K_M (3.82 flat) | 3.82 | 5.84 |
| all Q4_K (4.50 flat) | 4.50 | 6.88 |

The hot tier buys precision, not bandwidth: at 65% hot mass you read 8% more
bytes than served Q3_K_M and ~9% fewer than uniform W4. The win is that the
routed mass — the experts doing the work — carries Q4 error instead of Q3/Q5-mix
error, at all-Q3_K-like footprint.

**EP4 per-rank share (option A):** hot bank 47.0 GiB → 11.75 GiB/rank; cold
179.5 GiB → 44.9 GiB/rank. With ~29 GiB non-MoE (~7.3 GiB/rank) every rank
holds ~64–66 GiB in option A vs ~59 GiB in the served pack — comfortable on
96 GB cards with headroom for the F16 KV pool (310K cells × 16 KiB ≈ 4.9 GiB) and
activation scratch.

Formulas: `bytes(bank) = Σ_layers [e_hot·p_exp·bpw_hot + e_cold·p_exp·bpw_cold] / 8`;
`bytes/token = top_k · p_exp · bpw_eff / 8 · n_layer`; `bpw_eff = Σ_tier share_i · bpw_i`.

## 5. How `GGML_OP_MOE_EXPERT_BANKS` dispatches both banks — zero extra AllReduce

The backend (sibling branch, `ggml/include/ggml.h`) adds:

```c
GGML_API struct ggml_tensor * ggml_moe_expert_banks(
    struct ggml_context * ctx,
    struct ggml_tensor  * gu_base,   // [n_embd, 2*n_ff_base, n_hot]
    struct ggml_tensor  * gu_bonus,  // [n_embd, 2*n_ff_bonus, n_cold]
    struct ggml_tensor  * dn_base,   // [n_ff_base, n_embd, n_hot]
    struct ggml_tensor  * dn_bonus,  // [n_ff_bonus, n_embd, n_cold]
    struct ggml_tensor  * cur,       // [n_embd, 1, n_tokens] f32
    struct ggml_tensor  * ids,       // [n_used, n_tokens] i32 (global expert ids)
    struct ggml_tensor  * weights,   // [1, n_used, n_tokens] f32
    float situ_beta, float situ_lb);
void ggml_moe_expert_banks_set_ranges(tensor, base_first, base_stride,
                                      bonus_first, bonus_stride, n_expert_total);
```

Hot = `base` (`first=0, stride=1`), cold = `bonus` (`first=e_hot, stride=1`),
`n_expert_total=384`. Dispatch in `ggml_cuda_op_moe_expert_banks`
(`ggml-cuda/ggml-cuda.cu`): per bank, a strided `mul_mat_id` gather
(`ggml_mul_mat_id_set_expert_range(first_e, n_experts)`), SITU GLU
(`GGML_GLU_OP_SITU` with `situ_beta`/`situ_lb` op params), then the down
`mul_mat_id`, then the weighted slot sum — one op, two banks. The dispatch
decision per (token, slot) is a compare against the range table; ids are global
expert ids, banks are contiguous, no indirection tensor exists.

Fast path: the MMQ/TMA kernel (`ggml_cuda_mmq_tma_moe_expert_banks`) serves both
banks only when `base_first == 0 && base_stride == 1 && n_expert_total ==
gu_base->ne[2]` and both banks share the same type; mixed-type hot/cold
(Q4_K hot / Q3_K cold) deliberately takes the generic path (two strided
`mul_mat_id` launches + SITU + weighted sum). This is the current design, not a
limitation to hide: unifying dtypes is exactly what CPTQ calibration optimizes.

Why zero extra AllReduce:

1. The router is replicated — every rank computes identical logits, selection and
   weights (`expert_router_f32`, identical `ffn_gate_inp` after the permutation
   fold; there is no cross-rank routing decision to synchronize).
2. Expert weights are sharded by EP range; each rank reads only its own bank
   slices via the range table — no peer traffic is introduced by having two
   banks instead of one.
3. The op emits exactly one `[n_embd, n_tokens]` tensor, exactly where the
   single-bank op emitted one; the enclosing allreduce placement is unchanged.
   The banks are two disjoint weight tensors consumed inside one kernel launch,
   not two collectives.
4. Boundary layers bypass the op entirely and keep the stock
   `build_lora_mm_id` path.

Dispatch order inside the op: base bank for ids `< e_hot`, bonus bank otherwise;
the weighted slot sum and SITU are shared. `-sm tensor` EP splits bank bytes by
expert range per rank (`meta_expert_bank_ranges` in `ggml-backend-meta.cpp`);
`LLAMA_INKLING2_EXPERT_SPLIT` / `LLAMA_INKLING2_EXPERT_LAYOUT=contiguous|rotated`
control the pre-existing rotation interplay — for this scheme, contiguous.

## 6. Phase 2 — CPTQ calibration workflow

Goal: repair each expert's weights toward the reference model's function on the
quantized input distribution, *before* the Block-64 GPTQ step, layer by layer,
using the same traces for routing and for the Grams.

```
           calibration corpus (200K–400K tokens, deep-context windows,
           ≥ 8,192 tokens per layer for a full-rank 4608² Gram)
                          │
        ┌─────────────────▼──────────────────┐
        │ per layer l = 2..45 (sequential)   │
        │  x_q  = activations @ layer input  │  (from the quantized model so far)
        │  x_ref = same layer input, bf16 ref│
        │  H = Σ x_qᵀ x_q / N,  G = Σ x_qᵀ x_ref / N  (float64, streamed)
        │  diagnostics: rank, cond(H), drift=‖H−G‖/‖H‖
        └─────────────────┬──────────────────┘
                          ▼
        C = (H + λI)⁻¹ (G + λI),  λ = 0.01·mean(diag H)   (float64, Cholesky)
        cap ‖C − I‖_F/√D ≤ 0.25 (trust region);  H == G ⇒ C = I exactly
                          ▼
        per expert slab:  W*_gu = W_gu @ Cᵀ ,  W*_dn = W_dn @ C_midᵀ
        (chunked, float64 accumulate, cast at write-out, straight into pack.py)
                          ▼
        Block-64 Hadamard + Cholesky GPTQ → Q4_K/Q3_K (imatrix from same trace)
                          ▼
        shard-local w_dn pass: M_q = SiTU(X_q·W_gu_q), M_ref = SiTU(X_ref·W_gu_ref)
        H_mid = Σ M_qᵀM_q/N per TP shard;  repair C_mid; quantize w_dn
                          ▼
        pack hot/cold split → verify (this doc §2) → serve → KL/NMSE vs reference
```

Mechanics:

- Grams come from `RunningGramAccumulator` (`cptq_repair.py`), fed in chunks of
  whole rows from the trace dump; `.save()`/`.load()` gives the checkpointable
  `.npz` (schema v1, same role as `h_in_<L>` / `g_in_<L>` in the TPU
  `torad-tpu-cptq-calib-v1` archive; this port keeps the same key names so
  `save_cptq_calib_archive` consumers work unchanged).
- Repair: `compute_cptq_repair_operator(H, G, damp_rel=0.01, max_delta_rms=0.25)`
  → `CPTQRepairResult(c_eff, rel_delta_rms, was_clamped, drift_rel_l2, …)`.
  When `drift_rel_l2 < 1e-15` the operator is the exact identity — the no-op
  layer costs nothing.
- Apply: `apply_cptq_to_expert_chunk(w, c_eff)` — streaming over expert slabs
  and row blocks, float64 accumulation, never materializes a full expert f32
  slab bigger than `row_block × in_dim`.
- SITU intermediates for the `w_dn` pass: `compute_situ_intermediates(gu)` with
  the exact GGML formula (β·tanh(g/β)·σ(g))·(lb·tanh(u/lb)), β=4, lb=25 — the
  formula as implemented in `ggml-cpu/ops.cpp:ggml_situ_f32` and
  `ggml-cuda/unary.cuh`. (The TPU prototype's docstring gloss
  "silu(beta·gate)·(up+lb)" is not the implemented formula; the code paths agree
  with each other.) De-interleave TP4-packed gate/up into plain halves first.
- Sequential dependency: repairing layer l changes x_q for layers > l; the
  driver recomputes x_q per layer from the *repaired-so-far* model, matching
  the TPU driver's sequential CPTQ (never repair against a stale x_q).
- Acceptance: flip-count parity on the calibration windows (top-1/top-8
  agreement vs the reference model), KL(ref‖pack) ≤ agreed bound, then the
  23-session 262,144-token continuation and the hot/cold verifier end-to-end.

## 7. Verification status and open items

- `verify_hot_cold_gguf.py` builds the fixture and proves the *split mechanics*
  (router fold, bank addressing, metadata) are lossless. It does **not** prove
  quality — that is CPTQ + the eval above. The fixture uses F16 weights; the
  production path quantizes after repair.
- `--llama-bin` equivalence is wired but expected to report SKIP until the
  backend/loader branches land `ggml_moe_expert_banks` and the
  `*_exps_cold` tensor registration. Exit code 3 = harness not ready, not a
  failure of the model.
- The permutation digest (`permutation_sha256`) is computed identically to the
  pack tool (`hot_cold_moe.permutation_digest`) so a pack and its fixture can
  be cross-checked by hash.
- Open: measured routing histogram for e_hot=64 on the real corpus (the 65%
  point in §4 is illustrative until the route histogram from `route_histogram.py`
  is attached to this doc); EP balance ratios from a real partition; TMA-path
  eligibility once banks go mixed-type (currently generic path).
