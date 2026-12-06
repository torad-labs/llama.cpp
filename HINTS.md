# AKO4ALL — dense K-quant MMQ (Inkling 2 Small, sm_120)

## Goal
Minimize `us=` on every `DENSE` line printed by `test-inkling-kquant-tile --bench-dense`.
Runner: rented CloudRift RTX 5090 (sm_120, `rift5090`, hard stop 2026-12-06T22:18Z). No other GPU may be used for this loop.

## Bench contract
- Command: `scripts/ako4all/bench.sh <iter-label> [iters]` — incremental build + run on rift5090 via `on-box`. Iters default 30; verdict runs use 50+.
- Output: one `DENSE label=... type=... K=.. M=.. N=.. nmse=.. us=.. ok|FAIL` line per shape x batch, for q3_K/q4_K/q5_K/q6_K at K=4608, M in {6144,1536,4608,1536}, N in {23,46,92,256}.
- Ranking: median `us` across all 16 lines. An iter is valid only if every line prints `ok` (NMSE < 1e-3 vs CPU reference). Any FAIL invalidates the iter regardless of speed.

## Solution scope (edit these, nothing else in this loop)
- ggml/src/ggml-cuda/mmq.cu, mmq.cuh, mmq-few.cu, mmq-few.cuh
- ggml/src/ggml-cuda/mmq-tma-tiles.cu, mmq-tma-tiles.cuh, mmq-load-tiles.cuh, mmq-vec-dot.cuh
- ggml/src/ggml-cuda/mmq-config-blackwell.cuh

Do NOT touch: fattn-*, fuse-moe/topk-moe, AllReduce, common.cuh outside MMQ, tests/ (the bench is the oracle), or the untracked GLM/Q2 paths.

## Rules
- Commit per iter: only the files you edited + ITERATIONS.md. Never `git add -A` (the worktree carries ~177 unrelated dirty files).
- Keep GLM (IQ3_XXS) and default (non-MMQ) paths compiling; MMQ changes must be sm_120-gated or generic-safe.
- Do not change the bench: no editing of the test to weaken NMSE, no skipping shapes, no caching across calls.
- `git log` must show one `[iter N] ...` per iter before starting iter N+1.
- ncu lives at /usr/local/cuda-13.3/bin/ncu on the box (not on PATH); nsys beside it. SSH: `ssh rift5090 /usr/local/cuda-13.3/bin/ncu ...`. Counter access confirmed (CloudRift). The bench binary is at checks/torad-llama.cpp-d26a96/build-ako/bin/test-inkling-kquant-tile inside the on-box checkout.

## Verdict criteria (for [final])
- All 16 DENSE lines `ok`, full 50-iter run, speedup vs baseline = geomean of per-line ratios, call it out per shape family (q3_K/q4_K/q5_K/q6_K may move differently).
