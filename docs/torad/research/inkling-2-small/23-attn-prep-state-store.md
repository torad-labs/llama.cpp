# Conv-state store: multi-snapshot fold (E1)

Status: fix landed on `torad/inkling2-e1-multisnapshot-store` (off main 40db759dc);
report written when the multi-snapshot E1 match was implemented.

## The trace evidence

The 23x64k 4-card trace (build 5cdf50f8e, E1 default-on, `-sm tensor`, dspark verify)
showed:

- **0** `attn_prep_state_store` launches, though E1 was on by default and the store
  runs on every layer step
- **68,753** `k_set_rows<float, long, float>` kernels (the store's SET_ROWS)
- **67,433** `cpy_strided` kernels (the snapshot CONT, f32, one per store)
- the pair takes ~4.2% of GPU time in the window

E1 is the attention-prep fusion that folds a store's join + cont + set_rows into one
kernel (`attn_prep_state_store`). "E1 default-on" means `GGML_CUDA_ATTN_PREP_STATE_STORE_LEGACY`
was not set. The fold count on a spec-off build (single token per step, count = 1) was 72,
i.e. the matcher worked fine for the single-snapshot case and silently did nothing on the
4-card serving trace.

## E1 decline conditions (enumerated)

For a node to fold, all of these must hold. Each is listed with where it lives:

1. `GGML_CUDA_ATTN_PREP_STATE_STORE_LEGACY=1` - kills the E1 branch entirely.
   (`ggml/src/ggml-cuda/ggml-cuda.cu`, `attn_prep_store_legacy`)
2. The eval loop gates the whole attention-prep block on
   `concurrent_events.empty() && cuda_ctx->curr_stream_no == 0`. Concurrent events come from
   `GGML_CUDA_GRAPH_OPT=1` multi-stream concurrency, not from graph capture itself (graph capture runs
   with concurrent events empty and captures E1 fine); with multi-stream enabled, every attention-prep
   fusion, not just E1, is off. Ruled out as the cause: the same trace shows
   `attn_prep_kv_tail_f32` launching, which runs under the same gate.
3. The anchor node must be a dim-1 CONCAT (`node->op == GGML_OP_CONCAT && op_params[0] == 1`) -
   the join the store emits for its window parts. Other stores (non-rs-by-row) never reach E1.
4. The join chain may have at most 7 concatenated parts after the base part (parts[8] in the
   launcher, `parts.m >= 7` guard), and the whole chain must be dim-1 concats of the window.
5. The snapshot VIEW of the joined window must appear before the cont, with view_src == the
   window, F32, and its cont must be CONT, F32, contiguous, `ne[1] == view->ne[2]`.
6. The set must be SET_ROWS consuming the cont, with F32 or F16 rows.
7. (The decline that fired.) No further VIEW of the same window within 16 nodes after the set.
   With spec decode there are always further views (the next snapshots), so this failed
   everywhere on the 4-card run.
8. The fused span must fit the node budget (was 32; now 64) and pass
   `ggml_can_fuse_subgraph_ext`: COMPUTE flag on every node, all uses of every node in the
   span except the outputs (the set_rows), no OUTPUT-flagged node, view sources inside the
   span or constant.
9. `ggml_cuda_check_fusion_memory_ranges` must pass: no span-node source may overlap an
   output's buffer except across the span.
10. The launcher must accept it (window F32 contiguous, parts F32, ids I64, ncols/c0 math),
    else the fusion falls back to the unfused graph.
11. `-sm tensor` (TP): the store chain is device-local (the meta backend keeps LOCAL ops
    on-device), so the chain is matchable per device subgraph. Not a decline condition.
12. Dtype: everything along the chain is f32 on the serving path; a quantized store would
    fail (5)/(6).

## Root cause

With speculative decoding (dspark, draft depth 7), each verify step processes the draft
tokens as one ubatch of n tokens, and `build_conv_state_store` (fixed-rows RS path) emits
`count = min(n, 1 + n_rs_seq)` snapshots of the same window per layer per step, each a
`view -> cont -> set_rows` triple of the same window. `cparams.n_rs_seq` is set from the
draft model's rollback depth, so count is 8 for the target model in the trace.

Decline condition (7) was written to keep the fusion from capturing only one of several
snapshots of a shared window; it declined *all* of them. Every fold was lost, the cont
(cpy_strided) and set_rows ran as CUDA copies/kernels, and the graph grew by ~2 nodes per
layer per snapshot - ~4.2% of GPU time in the trace.

## The fusion-drop decision

Before this fix, the conv-state store was attacked from the kernel side
(`491e37750`, git: `torad/inkling2-batch-set-rows-cpy-06011a`, kept locally unmerged): fold the
store into the short_conv kernel itself. That fold measured wall-time-equal on the
single-GPU bench, and with `-sm tensor` the conv and its store can land in different meta
subgraphs, so the fold does not fire there at all. The 4-card trace then showed the original E1 path was never firing either, and the cause was not
the subgraph split: it was the multi-snapshot decline above. The graph-level fix was the right one: it covers every store path (short conv, GDN/ssm, hidden convs) and every split
mode, with one mechanism, instead of a special case inside one kernel. The short_conv fold
branch is kept for the record; E1 multi-snapshot is the path forward.

## Open question

The trace shows zero folds even for the *draft* model's decode steps. It was open whether the
draft also ran verify-width with spec decode on, or whether the draft never reaches the store
chain. It does not: `dspark` has no conv layers and no `build_conv_state_store` at all (it is a
Markov draft head over the target's hidden states), so the draft emits no conv-state store and
zero folds there is expected. Inkling2's draft-rollback check in `test-llama-archs`
(`check_draft_rollback`, n_rs_seq=2) is what exercises multi-snapshot stores end to end.

## The fix

The E1 matcher now parses the whole snapshot chain after the window join: it collects up to
16 (view, cont, set_rows) triples of the same window, fuses them into one span, and replaces
the span with one `attn_prep_state_store` launch per snapshot. All snapshots are validated
before the first launch (never a partial chain), `outs` carries every set_rows in the span, and
`GGML_CUDA_ATTN_PREP_STATE_STORE_LEGACY=1` still disables it. Concurrent events
(GGML_CUDA_GRAPH_OPT=1 multi-stream) still gate the whole attention-prep block as before.
Single-snapshot stores (spec off) still fold, but the new matcher is stricter about them: the window
view must immediately follow the last concat (no view may interpose), and a partial snapshot aborts
the fold. Serving shapes see the same folds as before; a store the new matcher declines is left to
the original kernels, so the stricter match is safe.

## The one-nsys verification for the next 4-card window

One nsys capture of the serving profile (the same 23x64k shape at 5cdf50f8e, with spec
decode on) after this change: `attn_prep_state_store` should be > 0 (one launch per
snapshot per layer step), `k_set_rows ~= 0`, and `cpy_strided` should drop by the same
count.

## Verification (build box, sm_89, CUDA 13, RTX 4090)

All runs on the build box in a dedicated build dir; no local builds on torad-server.

**Correctness**

- `test-llama-archs -a inkling2 -s 1234`: all pass; CUDA NMSE 3.45e-07 - identical to main
  (spec off, count == 1, the 72-fold path). The same binary shape before the fix returned
  NMSE 1.00e+00; see "found and fixed during verification" below. Re-run with
  `GGML_CUDA_ATTN_PREP_STATE_STORE_LEGACY=1`: NMSE 3.45e-07 again, legacy and default agree
  on this fixture.
  The multi-snapshot path is exercised by the inkling2 draft-rollback check
  (`check_draft_rollback`, n_rs_seq=2). GLM5NEXT concatenates its conv windows on dim 0, not
  dim 1, so it produces no E1 fold at all; it passes but covers nothing here.
- `--inkling-stack CUDA0`: OK.
- `test-backend-ops`: SET_ROWS OK, CPY OK, SHORT_CONV OK, ATTN_PREP group 244/244
  (STATE_STORE 8/8, others 238/238).
- `test-backend-meta-split` OK, `test-backend-meta-capture` OK, `test-server-step-loop` exit 0.
- Server unit suite `test_inkling.py` (GPU): 49/49 pass.
- `tunables.py check`: ok (581 params, 506 available).
- `wait_audit --check --alloc-check --contracts`: ok, 44 audited sites (anchors updated for the new line numbers).

**Spec-decode nsys (ngram spec decode, draft-n-max 7, greedy, seed 42, single GPU; model: the
synthetic inkling2 MoE fixture from the test suite, the model the whole graph fix was verified on,
not the Inkling 2 Small weights)**

Legacy (`GGML_CUDA_ATTN_PREP_STATE_STORE_LEGACY=1`) vs default:

| kernel | legacy | default |
|---|---|---|
| `attn_prep_state_store_kernel<float>` | 0 | **168** |
| k_set_rows (store) | 174 | 6 |
| snapshot CONT (`cpy_scalar` F32) | 168 | 0 |
| cpy_strided | 12 | 12 (unchanged) |

The snapshot CONT shows as `cpy_scalar` here because cpy.cu only takes the `cpy_strided<uint32_t>`
path when one side of the copy has `ne00 == 3`; the fixture's window does not. The 4-card trace
showed the snapshot CONT as `cpy_strided<uint32_t>` because Inkling 2 Small's short-conv window does
(ne00 == 3). The "cpy_strided drops by the same count" prediction holds for Inkling 2 Small; the
fixture run shows the same thing as cpy_scalar dropping to zero.

Greedy output text is token-identical between legacy and default.

**Review round (cross-lab) and fixes**

1. The fold now validates the whole snapshot chain before launching anything: all n snapshots go through
   `ggml_cuda_attn_prep_state_store_prepare` (host-side validation only, nothing enqueued) and only if all
   pass are the kernels launched. A chain that fails partway leaves the graph to run unfused instead of
   executing some snapshots folded and some not.
2. Partial-snapshot chains abort the fold: a view with no cont, or a cont with no set_rows, marks the
   span invalid; `span_len` is derived from the last committed snapshot, never from the walk cursor.
3. Chain rules tightened: a second view anywhere in a snapshot aborts it; the cont must read `view`
   directly (`cont->src[0] == view`); the launcher checks `states->src[0] == snapshot` and
   `states->type == F32`.
4. Launcher hardening: `set_rows` type F32/F16, non-null data pointers, `ids` contiguous and
   contiguous I64, `set_rows->nb[1]` aligned to the element size, part strides aligned to 4 bytes,
   and `0 < a.total <= INT32_MAX*256`.
5. The async launcher is split into prepare (host-side validation) and launch; the fold calls prepare
   for every snapshot first.

**Review round 2 (cross-lab) and fixes**

6. The state-store test compared nothing: every set_rows result was discarded and the test returned
   the cache tensor (a leaf), so `ggml_build_forward_expand` pulled in no nodes and the whole-graph
   comparison had nothing to check. The test now keeps one set_rows per snapshot, returns the last,
   forwards the rest via `forward_first()`, and gives each snapshot its own ids covering distinct
   cache rows, so the comparison checks every snapshot. SET_ROWS outputs are skipped in
   `initialize_tensors` (they are views of the cache).
7. Vacuity check: injecting a one-element shift into the kernel (`a.c0 + cp + 1`) makes the whole
   ATTN_PREP_STATE_STORE suite fail; reverting makes it pass clean. The test compares real values now.
8. Doc corrections: the fold reason in the fusion-drop section now names the multi-snapshot decline,
   not the meta-subgraph split; the single-GPU nsys model is named (the synthetic inkling2 MoE
   fixture); the cpy_scalar vs cpy_strided<uint32_t> distinction is explained; the count==1
   guarantee is stated as stricter matching, not identical matching; the build box is the RTX 4090.

**Found and fixed during verification**

The first build with the multi-snapshot fold returned NMSE 1.00e+00 on the inkling2
test. Root cause: try_fuse returns the number of nodes to skip *after* the current one,
and the main loop re-increments; the fold returned `span_len` instead of `span_len - 1`,
skipping the node after every fused store. One-line fix in `ggml-cuda.cu`
(`return span_len - 1`); inkling2 NMSE back to 3.45e-07, identical to main.

**Open items**

- The 4-card serving window is still the target for the serving-profile confirmation
  (one nsys capture; see above). The single-GPU spec-decode run above shows the fold
  working and greedy-identical output, but the 23x64k 4-card shape has not been
  re-profiled.
- The draft model question is closed: dspark is a Markov head with no conv layers,
  so the target's verify steps are the only store path in spec decode. The remaining
  unknown is whether the draft path appears in a serving trace at all, which the 4-card
  window answers.
