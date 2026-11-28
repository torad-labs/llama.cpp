# Inkling 2 Small TP4 Traced-Server Launch Failure: Investigation and v6 Diagnostic Arm

- **Date:** 2026-11-28
- **Scope:** Campaign `cuda-traced-server-launch-failure` (investigating `CUDA error: unspecified launch failure` under `nsys` on 4x RTX PRO 6000 S in v2, v3, and v4).
- **Reproduced off the 4-card box?** **No.**
- **Artifacts:**
  - v4 run: `~/.gemini/antigravity-cli/brain/c86bdf83-e09d-48b6-9d81-c4dfcbc3816d/scratch/4card-v4-results/4card-v4-results/` (see also [inkling2-4card-v4-combined-toks.md](inkling2-4card-v4-combined-toks.md) section 5)
  - v5 run: `~/.gemini/antigravity-cli/brain/c86bdf83-e09d-48b6-9d81-c4dfcbc3816d/scratch/4card-v5-results/`
  - Campaign forensics and buildbox logs: `.campaign/cuda-traced-server-launch-failure/scratchpad/forensics.md` and `repro.md`

## Verdict

**This fault does not reproduce off the 4-card RTX PRO 6000 box, and no memory-safety bug or engine `__trap()` was found.**

- **51 clean buildbox runs** (covering `head` at `98e1881a5` and the exact 4-card tarball binaries, ledger off vs on, untraced vs `nsys` node/graph modes, standalone `nsys 2025.3.2` and the cards' exact bundled `nsys 2025.3.1` with `libcupti.so.13.0`, plus both `cap` and `q3k` fixtures) all finished 23/23 warm turns and 46/46 two-turn replies with zero CUDA errors.
- **3 full `compute-sanitizer --tool memcheck` runs** (1-rank, 4-rank LL, and 4-rank live copy-engine) all completed 23/23 + 46/46 turns with `ERROR SUMMARY: 0 errors`.
- **Blackwell error-code probing (`errcode.cu`, sm_120a)** showed that plain out-of-bounds global/shared accesses report error `700` (`cudaErrorIllegalAddress`) and misaligned accesses report `716`, whereas `__trap()` reports `719` (`cudaErrorLaunchFailure`, "unspecified launch failure"). None of the engine's `__trap()` sites match the v4 log and kernel set.
- **v5 update (`ccc6e1079`, PR #314 + driver `595.91.07`):** replacing the 21,376 captured CE spin-wait kernels with `cuStreamBatchMemOp` (PR #314) on driver `595.91.07` survived `nsys --cuda-graph-trace=node` cleanly on `23 x 1 x 96` (1 turn, 23/23 replies, exit 0, 11 streams on GPU 0 vs 358 in v4). Because v5 only ran 1 turn (zero turn-2 admissions or reallocs), **2-turn `23 x 2 x 64` admissions remain the exact target for the 2-3 minute v6 diagnostic arm** in Section 4.

---

## 1. Forensics of the v4 Failure

- **Environment:** 4x NVIDIA RTX PRO 6000 Blackwell Server Edition (`GB202`, 188 SMs, 96 GB), driver `610.57.04` (CUDA 13.3), engine `main` at `98e1881a5` (`server-version.txt` `bff849a0d`, zero diff in engine paths), CUDA 13.0 build (`sm_120a`).
- **Profiler mismatch:** `nsys` loaded `/opt/nvidia/nsight-compute/2025.3.1/host/target-linux-x64/libcupti.so.13.0` and logged three warnings in `DIAGNOSTIC_EVENT`:
  - `Installed CUDA driver version (13.3) is not supported by this build of Nsight Systems. CUDA trace will be collected using libraries for driver version 13.0`
  - `Not all CUDA events might have been collected`
  - `No NVTX events collected`
- **Workload and abort point:** `launch-nsys.sh` ran `nsys launch --session-new=inkling_cc -t cuda,nvtx --cuda-graph-trace=node` on the TP4 DSpark plan without `GGML_LEDGER`. Warm pass (`23 x 1 x 32`) completed 23/23 (48.4 s). `nsys start` ran, followed by `23 x 2 x 64`. First slot reuse appeared at log time `2:39.167936` (slot 0, task 104); the last three turn-two admissions landed at `2:44.210866` / `.211146` / `.211372` (slots 11/21/3, tasks 127/126/128). At `2:46.847456` (~11 s into capture), the server aborted with exit status `134`:
  - `CUDA error: unspecified launch failure`
  - `current device: 0, in function ggml_backend_cuda_synchronize at ggml-cuda.cu:5841`
  - `cudaStreamSynchronize(cuda_ctx->stream())`
  - Backtrace: `ggml_backend_sched_alloc_graph <- llama_context::process_ubatch <- decode <- server_context_impl::update_slots`
  - The container could not read `dmesg`, so no Xid was captured.

### What finished in the trace vs what is missing after 9.26 s

The `.nsys-rep` / `.sqlite` export spans `11.725 s`, but CUPTI buffers stopped flushing before the abort:

- CUDA runtime API rows end at **`9.262770 s`** (all `1,106,543` rows return `0`; zero `cudaGraphExecUpdate` rows). The detecting `cudaStreamSynchronize` is in stderr only, not in the SQLite runtime table.
- GPU activity rows end at **`9.259643 s`**.
- Graph construction/clone metadata (`CUDA_GRAPH_NODE_EVENTS`) continues until **`9.568517 s`**, with no corresponding launch or GPU activity rows.

| GPU | Last exported GPU activity (stream, corr, end s) | Last exported graph activity |
|---|---|---|
| 0 | `ggml_cuda_batch_copy_inline_kernel` (67, 2502811, `9.259632`) | `5682:3453`, `k_set_rows<float,long,float>` (3413, 2502598, `9.259614`) |
| 1 | Same 59-block scatter (68, 2502816, `9.259633`) | `235:5573`, `mul_mat_q` (399, 2502166, `9.235438`) |
| 2 | Same 59-block scatter (69, 2502821, `9.259636`) | `236:5544`, `k_set_rows` (405, 2502167, `9.235202`) |
| 3 | Same 59-block scatter (70, 2502826, `9.259643`) | `234:5573`, `mul_mat_q` (411, 2502168, `9.235501`) |

Key findings from the trace tail:

1. **The trace does not contain the faulting launch.** GPU 0's last exported graph replay (`5682`, 1 target row, preceded by 128-row prefill `233` and 82-node `161`) has a zero-diff node set against earlier replay `2470330` (all 3,022 kernels and 432 copies completed, including all 96 CE adds, `l2_warm_experts_tma_kernel`, `attn_res_mix_split`, `attn_prep_state_store_kernel`, and final `k_set_rows`).
2. **New captures occurred after the activity cutoff.** After the 59-block ungraphed input scatters, all four ranks called `cudaStreamBeginCapture` (`9.195387-9.195393 s`). `CUDA_GRAPH_NODE_EVENTS` shows new whole-step captures `6985-6988` (4,189 source nodes/rank, `9.195-9.289 s`), clones `6989/6992/6991/6990` (`9.290-9.400 s`), and smaller captures/clones up to GPU 0 exec `7085` (49 nodes, `9.567965 s`). Whether the failing work was the first launch of a new capture, a replay, or a stepwise op cannot be determined from the truncated export.
3. **Peer telemetry at teardown:** `dmon.log` (`19:34:42-44`, just before `nsys-server.log` mtime `19:34:45`) shows GPU 0 at `SM=0%` and GPUs 1-3 at `SM=100%` with `mem=0%` on all four (~90 GB FB allocated). That matches peers spinning in host-staged CE waits after rank 0 stopped progressing, not proof that CE caused rank 0's fault. No direct P2P copies exist in the export (`GGML_CUDA_AR_COPY_PEER=0`; all exchanges use pinned host staging).

### v2 and v3 comparison

Both v2 and v3 ran **undrafted** plans (no DSpark, no PR #310) under `nsys --cuda-graph-trace=node` without `GGML_LEDGER`, and both lost the traced server during the same second-turn admission wave:
- **v2:** last first-turn release at `2:23.399`, then 17 launches ending at `2:23.517` (slot 19, task 182), then silence. Had 61 MiB free VRAM.
- **v3:** last first-turn release at `2:25.824`, then 17 launches ending at `2:26.383` (slot 21, task 182), then silence. Had **>8 GiB free VRAM per card**.
- **v4:** had ~6-7 GiB free VRAM per card and finally captured the CUDA abort message.

Conclusion: DSpark, PR #310, and VRAM exhaustion are not required to trigger the traced-server failure.

### Why `GGML_LEDGER` is ruled out as a fence or lifetime difference

The untraced v4 arms ran with `GGML_LEDGER=1` and finished 190 turns each (including 46/46 warm 2-turn passes after a 144-turn sweep, cap 128), while the traced arm omitted `GGML_LEDGER`. Source audit (`scripts/inkling2/serve.py`, `ggml/src/ggml-ledger.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu:291-394,12077-12097`) shows:
- `GGML_LEDGER=1` adds host metadata accounting (at most once per 5 s), `cudaMemGetInfo` (at most once per 1 s per device), non-blocking `cudaEventQuery` polling, and sampled start/end `cudaEventRecord` pairs on the existing compute stream (every 8 steps, skipped inside outer capture).
- It adds **zero** `cudaStreamSynchronize`, `cudaDeviceSynchronize`, `cudaEventSynchronize`, or `cudaStreamWaitEvent` fences, **zero** device-to-host tensor readbacks, and **zero** extra graph or compute-buffer lifetimes.
- The actual reserve/realloc allocator fence (`llama-context.cpp:3240-3249 -> ggml-backend.cpp:2213-2246,2780-2801`) synchronizes all backends unconditionally, independent of `GGML_LEDGER`.

---

## 2. Buildbox Reproduction Matrix and Findings

**Test bed:** buildbox (1x RTX 5060 Ti 16 GB, `GB206`, 36 SMs, `sm_120a`, driver `595.91.07` = CUDA 13.2).
**Binaries:** `head` (`98e1881a5` built Release with CUDA 13.0, `sm_120a`, `-lineinfo`) and `tarball` (`engine-98e1881-120a.tar.gz`, exact binaries from the v4 4-card run).
**Collectors:** standalone `nsys 2025.3.2.474` (`libcupti.so.13.1`) and bundled `nsight-compute-2025.3.1` `nsys 2025.3.1.0` (`libcupti.so.13.0`, reproducing the exact "Installed CUDA driver version (13.2) is not supported ... using libraries for driver version 13.0" diagnostic).
**Fixtures:** `cap` (2 experts, 256-wide, Q8_0; capturable whole-step) and `q3k` (8 experts, 2304-wide, Q3_K_M rotated by-expert layout).
**Routes:** `ll` (`GGML_CUDA_AR_COPY_THRESHOLD=0`, chunked/LL whole-step capture on 4 virtual ranks), `noouter` (`GGML_META_CAPTURE_LEGACY=1`, live copy-engine all-reduce on 4 virtual ranks), `one` (1 true rank). The exact 4-card captured-CE route hangs on 4 virtual ranks of 1 card (tracked separately and guarded in PR #311).
**Workload (`bench_lf.py`):** 23 sessions sharing an 18,285-token prefix + ~2,065 unique tokens; warm `23 x 1 x 32` -> `nsys start` -> profiled `23 x 2 x 64` (turn 1 adding 60-600 tokens) -> `nsys stop`.

| Label | Arm (route-ledger-trace) | Binset | Extra env / tool | Runs | Result | Wall / run |
|---|---|---|---|---:|---|---:|
| `smoke` | `ll-L0-none` | `head` | `FIX=cap` | 1 | ok 1/1 (23/23 warm, 46/46 prof) | 11 s |
| `split1` | `ll-L0-none` | `head` | `FIX=cap` | 3 | ok 3/3 | 11 s |
| `split1` | `ll-L1-none` | `head` | `FIX=cap` (52 `meta.capture`, 1,444 outer launches/rank) | 3 | ok 3/3 | 11 s |
| `split1` | `noouter-L0-none` | `head` | `FIX=cap` | 3 | ok 3/3 | 9-11 s |
| `split1` | `noouter-L1-none` | `head` | `FIX=cap` (0 outer launches) | 3 | ok 3/3 | 11 s |
| `trace1` | `ll-L0-node` | `head` | `FIX=cap`, `nsys 2025.3.2` (268,872 kernels, 87% graph nodes) | 3 | ok 3/3 | 16-18 s |
| `trace1` | `noouter-L0-node` | `head` | `FIX=cap`, `nsys 2025.3.2` | 3 | ok 3/3 | 20 s |
| `q3kprobe` | `ll-L1-none` | `head` | `FIX=q3k` (47 `meta.capture`, 1,418 outer launches) | 1 | ok 1/1 | 11 s |
| `q3knode` | `ll-L0-node` | `head` | `FIX=q3k`, `nsys 2025.3.2` | 1 | ok 1/1 | 18 s |
| `q3k-a` | `ll-L0-node` | `head` | `FIX=q3k`, `nsys 2025.3.2` | 3 | ok 3/3 | 18-19 s |
| `q3k-a` | `noouter-L0-node` | `head` | `FIX=q3k`, `nsys 2025.3.2` | 3 | ok 3/3 | 20-96 s |
| `q3k-a` | `one-L0-node` | `head` | `FIX=q3k`, `nsys 2025.3.2` | 3 | ok 3/3 | 11 s |
| `q3k-a` | `one-L0-none` | `head` | `FIX=q3k` | 3 | ok 3/3 | 8 s |
| `q3k-graph` | `ll-L0-graph` | `head` | `FIX=q3k`, `nsys 2025.3.2` | 1 | ok 1/1 | 45 s |
| `q3k-graph` | `noouter-L0-graph` | `head` | `FIX=q3k`, `nsys 2025.3.2` | 1 | ok 1/1 | 23 s |
| `tarball-a` | `ll-L0-node` | `tarball` | `FIX=cap`, `nsys 2025.3.2` | 2 | ok 2/2 | 15-61 s |
| `tarball-a` | `noouter-L0-node` | `tarball` | `FIX=cap`, `nsys 2025.3.2` | 2 | ok 2/2 | 17-20 s |
| `tarball-a` | `ll-L0-none` | `tarball` | `FIX=cap` | 2 | ok 2/2 | 11 s |
| `ncu-nsys` | `ll-L0-node` | `head` | `FIX=q3k`, `nsys 2025.3.1` (`libcupti.so.13.0`) | 3 | ok 3/3 | 18-66 s |
| `ncu-nsys` | `noouter-L0-node` | `head` | `FIX=q3k`, `nsys 2025.3.1` (`libcupti.so.13.0`) | 3 | ok 3/3 | 20-23 s |
| `ncu-nsys-tarball` | `ll-L0-node` | `tarball` | `FIX=cap`, `nsys 2025.3.1` (`libcupti.so.13.0`) | 2 | ok 2/2 | 15-31 s |
| `ncu-nsys-tarball` | `noouter-L0-node` | `tarball` | `FIX=cap`, `nsys 2025.3.1` (`libcupti.so.13.0`) | 2 | ok 2/2 | 17 s |
| `memcheck2` | `one-L0-none` | `head` | `FIX=q3k`, `compute-sanitizer --tool memcheck` (prefix 4096) | 1 | **0 errors**, 23/23 + 46/46 | 47 s |
| `memcheck4` | `ll-L0-none` | `head` | `FIX=q3k`, `compute-sanitizer --tool memcheck` (prefix 4096) | 1 | **0 errors**, 23/23 + 46/46 | 124 s |
| `memcheck4` | `noouter-L0-none` | `head` | `FIX=q3k`, `compute-sanitizer --tool memcheck` (prefix 4096) | 1 | **0 errors**, 23/23 + 46/46 | 212 s |

Harness notes: an initial 2-expert `q3k` fixture (`trace2q3k`) failed at load on `llama-model.cpp:492` (2 experts < 4 ranks) and was widened to 8 experts; `memcheck1` (23/23 + 46/46) lost its sanitizer footer on teardown and `memcheck3` hit a lingering port from `memcheck2`, both fixed before `memcheck4`. Every valid run above served all 69 slot launches on its own server process with zero bind errors and zero CUDA errors.

### Blackwell error-719 classification (`errcode.cu`, sm_120a, driver 595.91.07)

| Device fault triggered | Error at next `cudaStreamSynchronize` |
|---|---|
| `__trap()` | **`719` (`cudaErrorLaunchFailure`, "unspecified launch failure")** |
| `printf` then `__trap()` | **`719`**; stdout flushes before the host sees the error and survives `abort()` |
| Spin 2^22 polls then `__trap()` | **`719`** |
| Out-of-bounds global store (2^36 past buffer) | `700` (`cudaErrorIllegalAddress`) |
| Out-of-bounds shared store | `700` (`cudaErrorIllegalAddress`) |
| Misaligned 4-byte store | `716` (`cudaErrorMisalignedAddress`) |
| Store to freed mapped pinned host block | `0` (no error) |

Audit of engine `__trap()` sites against the v4 log and 90-kernel list:
- `fattn.cu:29` and `mmvq.cu:1589,2123` print `ERROR:` before trapping; `nsys-server.log` has no `ERROR:` line.
- Silent traps (`fattn-rel-fp8-pair.cuh:86,129,165,342`, `ssm-conv.cu:144`, `kpool-mask.cu`, `lightning-indexer.cu`, `chunk_gated_delta_net.cu`, `dsv4-hc.cu`) were disabled or are not Inkling 2 ops; none appeared among the 90 kernels in v4's trace.
- Remaining untested candidates that can surface as error `719` on `GB202`: `attn_res_mix_split`'s cluster `ld.shared::cluster` / `map_shared_rank` (`attn-res.cu:392,455-462`, explicitly gated to `GB202`), TMA kernels (`mul_mat_q_tma_q3_K`, `l2_warm_experts_tma_kernel`), or a driver/CUPTI fault inside node-level graph tracing.

### Coverage gaps: 1x RTX 5060 Ti (`GB206`) vs 4x RTX PRO 6000 (`GB202`)

| Dimension | Buildbox (1x RTX 5060 Ti) | 4x RTX PRO 6000 (v4) | Why buildbox cannot close the gap |
|---|---|---|---|
| Architecture / SMs | `GB206`, 36 SMs, 16 GB | 4x `GB202`, 188 SMs, 96 GB | Single card vs 4 physical PCIe cards |
| Driver | `595.91.07` (CUDA 13.2) | `610.57.04` (CUDA 13.3) | v4 hit a 13.3 vs 13.0 CUPTI mismatch |
| Streams on device 0 (`overlap.py`) | 10 streams | 358 streams | **36x** more concurrent streams on the collector |
| Largest captured graph | 282 kernel nodes | 4,988 kernel nodes | **18x** larger graph per launch |
| Exported records | 0.42 M records | 2.4 M records (in 11 s) | **6x** collector event rate |
| Captured CE all-reduce | 0 spin-wait kernels (`noouter` is live CE; `ll` is chunked LL) | 21,376 CE spin-wait kernels inside captured graphs | Captured CE hangs on 4 virtual ranks of 1 card (`#311`); `_ce_wait_new` and `_pace_*_sys` never run on buildbox |
| `attn_res_mix_split` (cluster) | 0 launches | 96 per 1-row step | Gated to `GB202` + 4608 hidden width (`attn-res.cu:455-462`); fixture is 512-wide on 36 SMs |
| `l2_warm_experts_tma_kernel` | 0 launches | 48 per 1-row step | Disabled under `card_shared` on virtual ranks (`ggml-cuda.cu:4269`); single-rank 512-wide Q3_K row (220 B) fails 16-byte TMA alignment (`l2-issue.cu:204-225`) |
| `mul_mat_q_tma_q3_K`, `mul_mat_q_few*`, `k_moe_weighted_sum` | 0 launches (`q3k` hits `mul_mat_q` / `tma_q45_K` / `mmvq_moe`) | Active in v4 | Shape-gated to full 4608 hidden width and real expert count |

The v4 trace tail ops (`k_set_rows`, `attn_prep_state_store_kernel`, `ggml_cuda_batch_copy_inline_kernel`) did run thousands of times on buildbox, both traced and under `memcheck`, with zero errors.

---

## 3. v5 Update (`ccc6e1079`, PR #314 + Driver `595.91.07`)

On 2026-11-28, the v5 4-card RTX PRO 6000 window ran `ccc6e1079` (including PR #314, which replaced captured AllReduce CE wait/bump/read-all spin kernels with `cuStreamBatchMemOp` stream memory operations) on driver `595.91.07` (CUDA 13.2) with the same `nsys` (`libcupti.so.13.0`, warning driver 13.2 unsupported) and `--cuda-graph-trace=node` without `GGML_LEDGER`:

- **Result:** Clean capture (`23 x 1 x 32` warm in 52.01 s, then `nsys start`, then `23 x 1 x 96` in 4.48 s: 23/23 valid tool calls, 92 prompt tokens / 467,965 cached tokens, 1,214 predicted tokens, 0 CUDA errors, clean shutdown, full `35 MB` `.nsys-rep` and `82 MB` `.sqlite`).
- **Collector load drop on GPU 0:** `76,451` kernels on **11 streams** (down from 358 streams in v4), largest graph launch `3,727` kernel nodes, `662,808` CUDA events collected, and **0** `ar_ce_wait_new` / `ar_ce_wait_peers` / `ar_ce_bump` / `ar_ce_read_all` kernels (only 606 `ggml_cuda_ar_pace_signal_sys` and 606 `ggml_cuda_ar_pace_wait_sys` pacing kernels alongside `ggml_cuda_ar_add_kernel_n`).
- **What v5 did NOT yet test:** v5 profiled only **1 turn** (`23 x 1 x 96`, 0 graph reallocs, 0 turn-2 admissions/slot-reuse prefill waves), whereas v2, v3, and v4 all failed during **turn-2 admissions** (`23 x 2 x 64`). v5 also changed two variables at once relative to v4 (PR #314 and driver `595.91.07` vs `610.57.04`).

---

## 4. Exact 2-3 Minute Diagnostic Arm for the Next 4-Card Window (v6)

Run this single short arm at the end of the v6 4-card window (~2-3 minutes wall time: ~50 s warm + ~20-30 s profiled 2-turn pass + ~20 s stop/export). It re-tests the exact v4 turn-2 admission failure window on the current `main` (PR #314+) and ensures that if error `719` still fires, the failing graph and last launched nodes are not lost in an unflushed CUPTI buffer.

### Sequence and flags

1. Keep the served TP4 plan unchanged, **without `GGML_LEDGER`**, and add two lightweight host-side trace flags to the server environment (for this diagnostic arm only, not the throughput arms):

```bash
export GGML_GRAPH_TRACE=1
export LLAMA_DECODE_TRACE=1
```

2. Launch under `nsys` with a 250 ms CUPTI flush interval (preserving the last ~2.5 s before any abort; note `--cuda-flush-interval` perturbs timing, so do not use it for clean throughput measurements):

```bash
nsys launch --session-new=inkling_v6_diag \
  -t cuda,nvtx \
  --cuda-graph-trace=node \
  --cuda-flush-interval=250 \
  <served llama-server argv>
```

3. Run the exact v4 trigger sequence:
   - Warm pass: `23` sessions x `1` turn x `32` max tokens (wait for 23/23).
   - Start capture: `nsys start --session=inkling_v6_diag`.
   - Profiled pass: `23` sessions x `2` turns x `64` max tokens (forces first-turn releases, turn-2 admissions, prompt eval, and fresh graph captures/instantiations).
   - Stop capture: `nsys stop --session=inkling_v6_diag -o inkling2_cc_4card_v6_diag`.

### Artifacts to record

- `inkling2_cc_4card_v6_diag.nsys-rep` and exported `.sqlite`
- Full `nsys-server.log` (combined stdout + stderr with timestamps, capturing `GGML_GRAPH_TRACE=1` build/reuse/UID + rows/seqs + meta capture/replay, `LLAMA_DECODE_TRACE=1` per-slot rows/positions, and any CUDA error/backtrace)
- `nsys-server-state.txt` (server exit code and `nsys --version` + CUPTI library path)
- `dmon.log` (`nvidia-smi dmon -s pucm -d 1` spanning warm through teardown) and `gpus.csv` (exact driver version)
- Xid check: `dmesg -T | grep -iE 'NVRM|Xid'` (or note explicitly if container permissions block kernel logs)

### Interpreting the result (decision tree)

- **If `23 x 2 x 64` completes cleanly under `--cuda-graph-trace=node`:** the 2-turn capture failure is gone on PR #314+ and this driver. Drop `GGML_GRAPH_TRACE=1`, `LLAMA_DECODE_TRACE=1`, and `--cuda-flush-interval=250` on future windows to get clean node-level profiles.
- **If it still aborts with error `719`:**
  1. Join the last `GGML_GRAPH_TRACE` / `LLAMA_DECODE_TRACE` lines with the flushed tail of `.sqlite` (now within <=250 ms of the fault instead of truncated 2.5 s early) to identify the exact graph UID, row shape, and last kernels launched before the sync error.
  2. Immediately switch to `--cuda-graph-trace=graph` (Table in Section 5) to capture a surviving profile and confirm whether removing CUPTI node instrumentation eliminates the crash.
  3. If the flushed tail points at a `GB202`-only kernel rather than CUPTI (`attn_res_mix_split`, `l2_warm_experts_tma_kernel`, or PDL), isolate it on the next short test with one switch at a time: `GGML_CUDA_ATTN_RES_MIX_LEGACY=1`, `GGML_CUDA_L2_EXPERT_WARM=0`, or `GGML_CUDA_PDL=0`.

---

## 5. `nsys` Flag Trade-Offs for a Surviving Capture

| Option | Command / setup | Expected stability | What you keep | What you lose |
|---|---|---|---|---|
| **1. Graph-level trace (recommended immediate fallback)** | `-t cuda,nvtx --cuda-graph-trace=graph` | High: removes per-node CUPTI instrumentation across 3,700-5,000-node graphs and avoids node-mode stream serialization | Per-graph launch/duration intervals, host CUDA API (`cudaGraphInstantiate`, `cudaGraphLaunch`, `cudaStreamSynchronize`), ungraphed copies/scatters, NVTX ranges, step-level timeline | Per-kernel, per-copy, and per-memset breakdown inside captured CUDA graphs (`cuda_gpu_kern_sum` will not attribute time to `mul_mat_q*`, `fattn_*`, etc. inside graphs) |
| **2. Upgraded Nsight Systems matching driver** | Install Nsight Systems `2026.1+` (CUPTI `13.2`/`13.3` matching driver `595`/`610`) with `--cuda-graph-trace=node` | High: eliminates the documented `libcupti.so.13.0` vs driver `13.2`/`13.3` version mismatch and CUPTI 13.3 graph memcpy/memset leak fixes | Full per-node kernel, copy, and memset timings inside graphs, plus host API timeline | Requires container image update or one-time CLI install on the rented host (~30 s); node-mode overhead still slightly perturbs tight launch skew |
| **3. Blackwell hardware CUDA trace (Nsight 2026.1+)** | Upgraded Nsight Systems `2026.1+` with hardware-assisted CUDA trace enabled on Blackwell | High: NVIDIA 2026.1 release notes specifically document Blackwell hardware trace as mitigating node-mode stream-parallelism reduction | Per-node GPU visibility with much lower CUPTI software instrumentation and serialization perturbation | Requires Nsight Systems `2026.1+` and compatible host driver/permissions (containers without perf/HW counter access may refuse HW trace) |
| **4. Current node trace + periodic flush (diagnostic only)** | `-t cuda,nvtx --cuda-graph-trace=node --cuda-flush-interval=250` | Same as v4/v5 node mode (does not prevent a crash, only preserves evidence) | Full per-node breakdown right up to <=250 ms before an abort | Periodic CUPTI buffer flushes add host stalls and distort throughput; use only for localization, not performance attribution |
| **5. Current node trace as-is (PR #314+ baseline)** | `-t cuda,nvtx --cuda-graph-trace=node` | Already survived v5 `23 x 1 x 96` cleanly on driver `595.91.07` (11 streams vs 358); unverified on `23 x 2 x 64` | Full per-node kernel/copy/memset breakdown with minimal extra host perturbation | If an abort occurs on turn-2 admissions, the last ~2-2.5 s of GPU activity remain unflushed in memory |
