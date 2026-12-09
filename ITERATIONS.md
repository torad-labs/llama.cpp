# AKO4ALL iterations — dense K-quant MMQ on RTX 5090 (sm_120)

Workspace: repo worktree on branch `opt/ako4all-kquant-dense`. Bench: `scripts/ako4all/bench.sh`.
Baseline numbers land here after the first on-box build.

| iter | change | DENSE geomean us | valid |
|------|--------|------------------|-------|

## baseline (iter 0)
DENSE label=q3_K_4608x6144_n23 type=q3_K K=4608 M=6144 N=23 nmse=2.450e-05 us=24.00 ok
DENSE label=q3_K_4608x6144_n46 type=q3_K K=4608 M=6144 N=46 nmse=2.448e-05 us=30.63 ok
DENSE label=q3_K_4608x6144_n92 type=q3_K K=4608 M=6144 N=92 nmse=2.465e-05 us=42.43 ok
DENSE label=q3_K_4608x6144_n256 type=q3_K K=4608 M=6144 N=256 nmse=2.449e-05 us=80.63 ok
DENSE label=q4_K_4608x1536_n23 type=q4_K K=4608 M=1536 N=23 nmse=2.506e-05 us=13.13 ok
DENSE label=q4_K_4608x1536_n46 type=q4_K K=4608 M=1536 N=46 nmse=2.530e-05 us=16.30 ok
DENSE label=q4_K_4608x1536_n92 type=q4_K K=4608 M=1536 N=92 nmse=2.518e-05 us=22.37 ok
DENSE label=q4_K_4608x1536_n256 type=q4_K K=4608 M=1536 N=256 nmse=2.492e-05 us=30.03 ok
DENSE label=q5_K_4608x4608_n23 type=q5_K K=4608 M=4608 N=23 nmse=2.497e-05 us=18.50 ok
DENSE label=q5_K_4608x4608_n46 type=q5_K K=4608 M=4608 N=46 nmse=2.481e-05 us=23.23 ok
DENSE label=q5_K_4608x4608_n92 type=q5_K K=4608 M=4608 N=92 nmse=2.520e-05 us=29.87 ok
DENSE label=q5_K_4608x4608_n256 type=q5_K K=4608 M=4608 N=256 nmse=2.502e-05 us=51.93 ok
DENSE label=q6_K_4608x1536_n23 type=q6_K K=4608 M=1536 N=23 nmse=2.495e-05 us=14.67 ok
DENSE label=q6_K_4608x1536_n46 type=q6_K K=4608 M=1536 N=46 nmse=2.464e-05 us=18.57 ok
DENSE label=q6_K_4608x1536_n92 type=q6_K K=4608 M=1536 N=92 nmse=2.436e-05 us=24.33 ok
DENSE label=q6_K_4608x1536_n256 type=q6_K K=4608 M=1536 N=256 nmse=2.465e-05 us=34.77 ok
geomean_us=26.40

## iter 1 — launch_bounds minBlocksPerMultiprocessor 1 -> 3 (mul_mat_q_few only)
Hypothesis (ncu): kernel is register-limited (252 regs -> 2 blocks/SM, 16.7% occupancy, 1.13 waves, partial-wave tail ~50% for 384-block grid). Forcing 3 blocks/SM (<=170 regs) should fill the partially-empty wave.
Result: geomean 27.38 us (+3.7% vs 26.40). Only q3_K_4608x6144_n23 improved (-13.3%); everything else flat-to-worse (q5_K_4608x4608_n23 +24.9%, q4_K_4608x1536_n23 +13.9%) — spills eat the occupancy gain.
Action: reverted in iter 2. Takeaway: register-capped occupancy is not the lever here; the kernel wants its 252 regs.

## iter 2 — MMQ_FEW_MAX_CLUSTER 8 -> 16
Hypothesis: more K-split cluster per dense tile fills the grid better (q3_K n23 grid = 384 blocks ~1.13 waves at 2 blocks/SM).
Result: INVALID — cudaOccupancyMaxActiveClusters fails for 16 on sm_120 (16 exceeds the portable/enabled cluster size), bench aborted with CUDA error after the q3_K group; q4_K/q5_K/q6_K lines never printed. Aborted lines are not a measurement.
Action: reverted to 8. bench.sh now hard-fails (exit 3) unless all 16 DENSE lines print ok — a partial/crashed run can no longer pass as an iteration.

## iter 3 — ring stages 2 -> 3 for all K-quants
Result: geomean 26.58 us (+0.7%, noise). q4_K_n23 +6.6% (14.00 vs 13.13), rest flat. No win.
Action: reverted to type-dependent stages (Q6_K=3, else 2). nsys shows classic mul_mat_q (48/96/128-col) dominates GPU time, not the few-path: (q3_K,128) 69.3 us, (q5_K,128) 39.5 us, (q3_K,96) 31.0 us, plus ~10 us stream_k_fixup total. Next: tune the J (tile-width) selection for the dense classic path.

## iter 4 — Blackwell-wide-J K-quant configs (full set)
Hypothesis: the dense >56-col shapes fall back to Ampere configs (256 threads, 1 block/SM); Blackwell-native 128-thread/2-block entries at J=64..128 should win like the existing 64-row configs.
Result: mixed. Wins: q4_K_n92 -9.0%, q6_K_n46 -4.8%, q6_K_n92 -4.5%. Losses: q3_K_n256 +31.5%, q5_K_n256 +22.7%, q5_K_n92 +14.4%, q6_K_n256 +11.1%, q3_K_n92 +6.2% (Blackwell wide-J picked over Ampere). Geomean +6.4% overall — bad trade.
Action: pruned to the winners only (Q4_K 96, Q6_K 48+96), re-benched as iter-4b.

## iter 4b — Blackwell wide-J pruned to winners (Q4_K 96, Q6_K 48+96)
Result: geomean 26.13 us (-1.0% vs baseline). Targeted lines improved: q4_K_n92 -7.7%, q6_K_n46 -3.4%, q6_K_n92 -6.6%.
q4_K_n23/q6_K_n23 +2.5-3.4% (untargeted path; timing noise level). Kept.
