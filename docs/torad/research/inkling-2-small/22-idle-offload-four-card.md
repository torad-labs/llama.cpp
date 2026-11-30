# 22 · Idle offload and save/restore (#325) on the four-card box

Measured on 2026-11-30, 06:10-08:30 UTC, on `pro6000-4x` (Vast 63153417: four RTX PRO 6000 Blackwell Server Edition cards, PCIe 5 x16, 1.5 TB host RAM). Engine: `main` at `af3e61d51` (#329 merged), against `08f6387ef` before it. Both were built the same way for `sm_120a`. Profile: `serve.py --profile tensor-4 --ubatch-size 2048 --keep-graphs 64`, which gives 23 slots, a 6,029,312-cell q4_0 `--kv-mixed` pool, q8_0 SWA, the DSpark draft at depth 7, `-sm tensor` over four cards and `--cache-ram 262144`. The compact results are in `data/idle-offload-20261130/`; the full server logs and the nsys traces (`lanes2.nsys-rep`) stay on the box's kept disk under `/workspace/m325/results/`. The harnesses are `scripts/inkling2/churn.py` and `scripts/inkling2/snapshot_return.py`; the PCIe probe is `data/idle-offload-20261130/pcie_bw.cu`. The box ran 2.27 h (about $16) and was stopped with its disk kept.

## What it means

- Returning conversations are the big win. A conversation idle-offloaded to host RAM comes back in **0.40 s at 32k tokens, against 9.9 s cold**, and in **0.87 s at 128k tokens, against 34.9 s cold**. Replies after a restore equal a cold reread of the same history.
- Decode throughput is unchanged: 414 tok/s against 420 tok/s at 23 streams (mean of three runs each; the run-to-run spread is 375-446).
- Under pool pressure no request that was already decoding failed. Every rejection was a retryable `pool_pressure_error`.
- Isolation held: no turn ever held another session's code word.
- **Two numbers miss badly.** The four per-card lanes do run at once, but a snapshot moves at **2% of PCIe on save and 7% on restore**. And about **0.3 s of every save and about 0.15-0.23 s of every restore runs on the server's main thread**, so offloads and restores stall all decoding streams. The cause is in section 3.

## 1. PCIe ceiling (pinned `cudaMemcpyAsync`, this box)

| | one card alone | four cards at once, each | four cards, sum |
| --- | ---: | ---: | ---: |
| D2H, 64 MiB and 512 MiB | 57.3 GB/s | 48.7-52.1 GB/s | 201-202 GB/s |
| H2D, 64 MiB and 512 MiB | 57.5-57.6 GB/s | 52.9-54.1 GB/s | 214-215 GB/s |

That is about 5x the RTX 5060 Ti numbers in #329, which were 11.5 and 13.5 GB/s raw.

## 2. Snapshot save and restore at about 32k and 128k tokens

The server was otherwise idle and `--slot-idle-offload` was 30 s. Each row gives two captures: one without CUDA tracing, then one under nsys. Bytes and times come from the server's own `slot_offload` and `cache_restore` lines.

| history | snapshot | save | restore | TTFT on return | cold TTFT | reread TTFT (`cache_prompt` off) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 36,121 tokens | 1.520 GB (4 checkpoints) | 458 / 489 ms = **3.3 / 3.1 GB/s** | 107 / 113 ms = **14.2 / 13.4 GB/s** | **0.40 / 0.44 s** | 9.9 / 10.3 s | 7.8 / 7.8 s |
| 144,212 tokens | 3.157 GB (7 checkpoints) | 824 / 842 ms = **3.8 / 3.75 GB/s** | 213 / 226 ms = **14.8 / 14.0 GB/s** | **0.87 / 0.94 s** | 34.9 / 35.4 s | 33.9 / 34.5 s |

Against the sums in section 1, a save reaches 1.6-1.9% of the D2H ceiling and a restore reaches 6.3-6.9% of the H2D ceiling. On one 5060 Ti, #329 measured 7.6 GB/s D2H and 9.5 GB/s H2D. A save on four PRO 6000 cards is slower than that single-card figure.

Under churn (section 4), snapshots were more fragmented: 15,000-40,000 copies against 106 here. A restore there took a median of 520 ms (p90 867 ms, max 2,563 ms) for a median of 0.66 GB, about 1.3 GB/s. A save took a median of 403 ms for 0.92 GB.

## 3. Lane overlap, and where the time goes (nsys, per-card timelines)

The per-card lanes overlap. In every save and every restore, all four cards carry equal shares in the same 25 ms bins: 4 x 105 MB of target state and 4 x 22 MB of draft state at 32k, and 4 x 355 MB and 4 x 81 MB at 128k. Each card's copy engine, though, is busy only 2-9% of the window. Each transfer runs as two phases, one after the other:

1. **Phase one runs on the server's main thread.** This is the thread that launches the decode graphs: 4,765 of the trace's graph launches came from it. On it, synchronous copies go straight between the device and **pageable** memory in the snapshot blob:
   - at 32k: 687 MB D2H over about 280 ms (save) and 825 MB H2D over about 150 ms (restore);
   - at 128k: 776 MB over about 290 ms and 914 MB over about 210 ms.

   These copies are the `write_tensor_now` and `read_tensor_now` rows: the `--kv-mixed` F16 hot-ring pairs, the reclaimable SWA rows and the recurrent rows (`src/llama-kv-cache.cpp:4705`, `:5033`, `:5347`, and `src/llama-memory-recurrent.cpp`). They are read before the call returns, because other sequences can reuse those rows. Their size is roughly the same at 32k and at 128k. The hot ring explains it: a session can own up to 23,552 hot pairs of 32 KiB each, 771 MB, when few others are active.
2. **Phase two runs on the background lanes.** It moves the deferred rows through pinned staging. For restores it is fast: 4 x 105 MB H2D in about 12 ms, about 35 GB/s aggregate. For saves it is slow: about 0.6 GB/s per lane, 175 ms for 4 x 105 MB, while each copy engine is busy only about 3 ms. That is host-side work. My guess, not verified, is first-touch page faults on the freshly allocated snapshot blob.

Phase one's own copies also run one at a time. In a 32k save, the copy engines of cards 1-3 are busy about 12 ms each of the main thread's 248 ms. `data/idle-offload-20261130/lanes-overlap.txt` lists every thread, card and memory kind.

Phase one is why the GB/s figures are low, and why decode stalls: while it runs, the main thread issues no decode step. In both churn runs, the gaps between streamed chunks of the decoding conversations were longer whenever an offload or restore was in flight. In the second run, 7.2% of gaps were over 1 s inside transfer windows, against 0.40% outside, and p90 was 0.88 s against 0.27 s (section 4).

The fix that follows from this: move the "now" rows off the main thread without losing their ordering. Copy them device-to-device into lane-owned device scratch on the compute stream, which takes milliseconds, and let the lane move that scratch to the host through pinned staging. Then check the lane D2H drain against first-touch faults on the blob. The hot ring dominates phase one, so the stall exists on a single card too, and a builder can iterate on buildbox. The four-card numbers above are the reference.

## 4. Churn: more conversations than slots, offload at 60 s

`churn.py --conversations 80 --seconds 900`, first messages log-uniform over 2,000-32,000 tokens, idle gaps of 20-200 s, 192 tokens per reply:
- 150 turns, all succeeded: no 503 and no failed stream.
- 70 returning turns, every one restored from host RAM. None was still resident and none was reread.
- 47 idle offloads and 73 restores; the prompt cache had 73 hits and 0 evictions.
- TTFT in this run measures waiting for a free slot behind cold prefills: 80 conversations of up to 32k tokens on 23 slots. Cold p50 was 458 s and restored p50 was 316 s. It is not a restore cost; section 2 has that.

A second run, cut so that cold prefill does not swamp the measurement: `churn.py --conversations 60 --seconds 900 --prompt-min 1000 --prompt-max 8000 --gap-min 40 --gap-max 160 --max-tokens 256`.
- 370 turns, all succeeded: no 503 and no failed stream.
- 310 returning turns: 267 restored from host RAM, 43 still resident, none reread.
- 47 idle offloads, median 266 ms and 3.2 GB/s. 304 restores, median 383 ms and 2.3 GB/s, max 1,556 ms.
- TTFT on return is still dominated by waiting for a slot. A restored turn's median was 6.0 s (p90 31.9 s), and a resident turn's was 8.9 s (p90 32.5 s). Under this load a restore adds nothing measurable to time to first token.
- Gaps between streamed chunks, inside transfer windows against outside:

  | | chunk gaps | p90 | p99 | max | over 1 s |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | offload or restore in flight | 11,522 | 0.88 s | 1.44 s | 1.97 s | 830 (7.2%) |
  | none in flight | 82,088 | 0.27 s | 0.79 s | 1.50 s | 329 (0.40%) |

  Admissions also fall inside these windows, so not every extra gap belongs to the transfer. The main-thread copies in section 3 are 150-290 ms per transfer, which matches the size of the shift.

## 5. Isolation (`scripts/glm53/isolation.py`)

`--sessions 46 --turns 4 --filler 2000 --filler-max 30000 --think 75 --stagger 1 --max-tokens 400`. The think time is longer than the 60 s offload, so later turns return from host RAM.
- 184 turns, 46 of them dropped part-way by the client, 0 errors.
- **0 turns held another session's code word**, in the reply or in the reasoning.
- All 57 turns that finished an answer gave back every word of their own.
- The other 126 turns hit the 400-token limit while still reasoning, with an empty reply. That is the harness's budget, not a lost context.

A second run turned reasoning down (`reasoning_effort` 0.0) and gave 800 tokens: `--sessions 40 --turns 3 --filler 2000 --filler-max 20000 --think 75`.
- 120 turns, 38 dropped part-way by the client, 0 errors.
- 0 turns held another session's words.
- All 81 turns that finished gave back every word of their own; 72 of them were later turns, taken from the cache.
- 39 hit the token limit while still reasoning.

Across both runs, 304 turns, no turn leaked and no finished turn lost a word.

## 6. Pool pressure

A 524,288-cell pool, `churn.py --conversations 40` with prompts of 16,000-48,000 tokens, gaps of 0-5 s, 768 tokens per reply, 360 s:
- **0 requests that had streamed tokens failed**, and the log has no "Context size has been exceeded".
- 48 admissions were rejected (`requests_rejected_pool_pressure_total 48`), all with `pool_pressure_error` and `retry_after 1`, and all succeeded on retry. 46 of them came as HTTP 503. Two came as an SSE error event after an HTTP 200, because the stream had already opened. A gateway should key on the error type, not only on the status.
- 2 pressure offloads and 15 idle offloads.

## 7. Throughput against `08f6387ef` (`scripts/glm53/rate.py --sessions 1 23 --greedy --tokens 256`, three runs each)

| | 1 stream, tok/s | 23 streams, tok/s in all |
| --- | --- | --- |
| `08f6387ef` | 89.4, 83.2, 85.8 | 446, 375, 438 (mean 420) |
| `af3e61d51`, `--slot-idle-offload 60` | 89.5, 89.2, 79.4 | 441, 380, 421 (mean 414) |

The difference is within run-to-run noise.

## 8. Sizing `--cache-ram`: the startup line against real snapshots

The startup line says `target ... 35686.0 B/token` and `draft ... 2448.3 B/token` at 32,768 tokens: global 9,216 B/cell, hot 32,768 B/pair up to 23,552 pairs, SWA 87,040 B/cell x 1,024, fixed 6.49 MB per sequence. That is 38.1 KB/token in all.

A least-squares fit over 360 saves gives **bytes = 12.5 KB x tokens + 119 MB x checkpoints + 6 MB**, with a median error of 3%. The startup line has no term for checkpoints, and checkpoints are most of a typical session. By history length:

| history | saves | median snapshot | median checkpoints | per token |
| --- | ---: | ---: | ---: | ---: |
| under 1k | 50 | 60 MB | 1 | 193 KB |
| 1k-10k | 77 | 810 MB | 6 | 107 KB |
| 10k-40k | 232 | 908 MB | 6 | 50 KB |
| 144k | 1 | 2.49-3.16 GB | 7-8 | 17-22 KB |

So 256 GiB holds about 280 sessions of 10k-40k tokens, or about 80 sessions of 128k tokens. Size the cache from the number of sessions times about 0.9 GB, plus 12.5 KB per token beyond 40k, not from the startup line.
