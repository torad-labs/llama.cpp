# W4A8 expert quantization: H128 / per-channel vs group-96 on Inkling-2-Small

Date: 2026-12-06 · script: `scripts/inkling2/w4a8_h128_eval.py` · raw rows: `/tmp/w4a8-eval.json`

Motivation: TPU-side findings (FoR pass) suggested per-channel W4A8 beats G96-style group quant
(relL2 0.216 vs 0.298), improved further by a block-128 Hadamard rotation (error cut 1.83–2.42x).
Question: does that transfer to Inkling-2-Small's routed experts, or do we keep the model's
group/block-quantized layout?

## Method

- Source: pinned abliterated checkpoint `benthecarman/Inkling-2-Small-abliterated @ e4853745`
  (the exact bytes the pack is built from). There is no bf16 master for the experts — the upstream
  ships them pre-quantized — so **the reference is the dequantized served weights**, and relL2
  measures re-quantization damage, not distance to pretraining weights.
- NVFP4 layers (0–39): e2m1 nibbles × e4m3 per-16 block scale × per-expert `amax/denominator`
  (recipe lifted from `conversion/inkling2.py` `_dequant_expert_chunk`). MXFP8 layers (40–47):
  e4m3 × ue8m0 per-32 block scale. Both decode to fp32.
- Layers 0, 16, 32 (NVFP4) and 40, 47 (MXFP8); experts {0, 1, 2, 137, 255, 383};
  tensors `w13_weight` (gate+up, [4608, 4608]) and `w2_weight` (down, [4608, 2304]).
- Schemes (all int4 unless noted): `g96_asym_int4` (unsigned, per-96-group min/max),
  `pc_s4_int4` (per-output-channel symmetric, absmax/7), `h128+pc_s4_int4` and `h128+g96_int4`
  (block-diagonal signed 128-Hadamard applied before quantization, inverted after; sign flips
  fixed seed 20260606), `pc_s8_int8` (per-channel int8).
- `relL2 = ||W − Ŵ||_F / ||W||_F` computed in float64; n = 30 per scheme per tensor kind.

## Results (mean relL2, max in parens)

| scheme           | w13 (n=30)      | w2 (n=30)       |
|------------------|-----------------|-----------------|
| g96_asym_int4    | 0.0971 (0.0988) | 0.0974 (0.0999) |
| h128+g96_int4    | 0.0957 (0.0957) | 0.0956 (0.0957) |
| h128+pc_s4_int4  | 0.1585 (0.1589) | 0.1514 (0.1518) |
| pc_s4_int4       | 0.1613 (0.1667) | 0.1556 (0.1672) |
| pc_s8_int8       | 0.0088 (0.0090) | 0.0085 (0.0092) |

Layers 40/47 (MXFP8-sourced) behave identically to 0/16/32 (NVFP4-sourced): the scheme ranking is
a property of the weight distribution, not of the source encoding.

## Findings

1. **Per-channel symmetric int4 is decisively worse here** (0.156–0.167 vs 0.097 for G96) — the
   opposite ordering from the TPU/FoR numbers. This model's expert rows have no single dominant
   outlier channel; 96-wide asymmetric groups already capture the structure.
2. **H128 helps but only marginally**: ~1.4–2% lower relL2 on top of G96 (0.0957 vs 0.0971), and
   does not rescue per-channel int4 (0.1585 vs 0.1613). Not worth a rotation pass in the kernels
   for this model on this evidence.
3. **int8 is ~11x better than int4 in weight space** (0.0088 vs ~0.097) but costs 2x the bytes;
   consistent with keeping int8 (or better) only where it is already the plan (router analysis
   below, KV if ever needed).
4. **Router (`ffn_gate_inp.weight`, 384×4608 bf16, BF16 in the pack):** Q8_0 relL2 = 5.6e-3;
   top-8 routing flips on isotropic gaussian probes ≈ 6–7% (max |Δlogit| ≤ 0.033, mean 0.0044;
   layers 0/16/32). The TPU 1.18–1.23x router win is an MXU-throughput effect and does not
   transfer to this CUDA path (~85 MB/token of router bytes, <2% of per-token traffic). Flips on
   real (anisotropic) hidden states would likely be rarer, but there is no free win here; do not
   repack the router to Q8_0 without a KLD eval on real hidden states.
5. The pack's current scheme (group/block asymmetric int4 family — K-quants in the Q3_K_M pack,
   NVFP4/MXFP8 in the source) is already at the right operating point for this model. Switching
   expert quantization to "per-channel W4A8 + H128" would be a regression (~60% higher weight error).

## Caveats

- Reference is the *served* weights, not a bf16 master (none exists for the experts); absolute
  numbers are "damage from re-quantizing what we serve". Cross-scheme comparisons are unaffected.
- relL2 is a weight-space metric; it does not measure downstream logit/KLD impact. For the router
  claim a pack-level KLD run would be the confirming experiment (costs one pack build + one eval
  run on the four-card box); flagged as a follow-up, not done here.
- H128 used one fixed sign pattern (seed 20260606); variance across sign draws was not measured.

## Action

None for the pack. Keep G96-style grouping for int4 experts; keep BF16 router; keep int8 for the
router only if a KLD eval ever justifies it. Supports leaving `--cache-type-v q4_0`+`--kv-mean-center`
as the KV-side win (landed in this branch) and skipping the H128 kernel work for experts.
