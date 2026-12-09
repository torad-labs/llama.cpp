IMPORTANT: Ensure you’ve thoroughly reviewed the [AGENTS.md](AGENTS.md) file before beginning any work.
This codebase is yours: what it's for and how it's built are your calls, and you'll keep building on it.

<!-- campaign:start -->
## Campaign

This repo uses the new `campaign` CLI (`campaign help`) configured in `.campaign/settings.toml` (inspect with
`campaign setup --show --json`).

- **Unattended worktree campaigns (default for features, fixes, integrations):** write a concise Markdown goal
  file with executable checks and launch `campaign hand <name> <goal.md>`. Track with `campaign status [<name> | --all]`
  and `campaign queue`, reply to prompts with `campaign origin reply <name> <ask-id> "<answer>"`, pause/resume with
  `campaign hold` / `campaign resume`, and tear down superseded runs with `campaign cancel <name> "<reason>" --force`.
- **Interactive Live Mode:** follow the `campaign` skill (`blocks/live.md` and `references/host-routing.md`). Keep
  the coordinator thin, enforce every allowlist/effort rule in `campaign setup --show --json`, and archive finished
  child sessions once collected.
- **Cross-lab verification bar (critical & blocker only):** every non-trivial change is verified by a fresh
  cross-lab verifier from the kernel allowlist below. Re-loop to the builder ONLY for critical or blocker bugs
  (wrong math/numerical divergence, memory corruption/OOB/crash/deadlock/real race, build break, GLM 5.3 regression,
  or broken core feature contract) - log minor concerns/nits without blocking merge.
- **Remote builds & GPU tests:** `[remote]` in `.campaign/settings.toml` routes builds/tests to CloudRift RTX 5090
  via `on-box` (`buildbox`). Always use a dedicated build directory per checkout and per-command GPU locks (`flock`).
- **Legacy ledger:** `.campaign/ledger.toml` holds historical row tracking from the previous workflow and is reconciled
  directly as rows land (the old `campaign next`/`claim`/`done`/`gate`/`feature` subcommands are retired).
<!-- campaign:end -->

## Changing shared code (Marcos, 2026-11-22)

The goal is throughput and better engine management, not upstream compatibility. llama.cpp keeps its decode
paths generic so every model and backend fits; this fork does not owe that.

- Change anything the work needs: drop compatibility machinery, restructure how decode and the engine are run,
  and write code made specifically for Inkling 2 Small where that makes it serve better.
- The primary serving target is Inkling 2 Small. Inkling 2 Mini is served too and has its own lane; a kernel
  or path shared by both architectures serves both, and the row note says which targets a change serves.
- Two limits: GLM 5.3 serving must keep working, and other models must not be completely wrecked.
- Prefer a model-specific path or a `..._LEGACY` switch when the shared version would hurt another served
  model; when the change helps everyone and GLM stays green, land it shared without ceremony. Bit-identical
  is the strongest proof when it comes for free, but a measured divergence is allowed when it is worth it.
- Say what you changed, and the measurement behind it, in the commit message or row note.

## Boxes and GPUs (Marcos, 2026-11-22)

- Plain `on-box` (ssh host `buildbox`) is the 64-core Vast RTX 5060 Ti build and correctness box (`sm_120a`).
  RTX 5090 throughput and L2 measurements go to CloudRift via `ON_MAC_HOST=gpubox on-box` (or
  `ON_MAC_HOST=qgre-rift5090 on-box`). Rent another 5090 if the work needs one. Nothing new runs on this
  machine's local cards.
- The four-card RTX PRO 6000 Inkling box tests a batch of changes after they are made: one test and profile
  window per batch on that box, then stop the box, and every seat iterates against its recorded numbers from
  the 5090s. Profile once per window; do not re-profile piecemeal.
- Never touch or stop the other RTX PRO 6000 box: it serves GLM and Marcos works through it.
- When a rented 4x RTX PRO 6000 box packs a new ~256 GiB GGUF, keep the box stopped (`rig vast keep`) or save/upload the pack before destroying it so we never pay twice to re-pack the same weights.

## Benchmarking Inkling 2 (Marcos, 2026-12-09)

NEVER run short-prompt or 128/256-token decode bursts to benchmark Inkling 2 serving, and never write ad-hoc short decode scripts. Short bursts hide 200k+ attention cost, prefix-cache hits, multi-turn 1k-4k tool-output prefill, checkpoint creates/restores, and real staggered fleet concurrency, so their tok/s numbers are useless for production serving.

- Always benchmark a live Inkling 2 server with `scripts/inkling2/agentic_bench.py` (real Claude Code sessions: coding system prompt, 25 tool schemas, 200k/240k repo snapshots, 6 turns with 1,000-4,000 token tool outputs, 512-768 generated tokens, staggered fleet at `c=1,8,23`).
- `agentic_bench.py` enforces `>= 200k` context tiers, `>= 512` max tokens, and `>= 2` turns by default. Never treat `qualify.py balanced` (128 tok), `search.py` short bursts, or `cc_turns_bench.py` 256-token presets as serving throughput numbers.

## Host-side tensor memory

- Host-side code (tests, tools, loaders, fixture writers) never holds a full f32 copy of a large tensor.
  Generate, convert and upload in chunks of whole rows or blocks, so peak host memory stays near the
  tensor's stored size plus one chunk. On 2026-11-17 the MUL_MAT_ID case in test-backend-ops at 384 experts
  built its whole 384x2304x4608 weight tensor as one f32 array, about 16 GB, before quantizing it, and hung
  for 22 minutes under memory pressure; the same case in chunks of about 16M values peaks near its quantized
  size, about 2.3 GB.

## Models allowed for kernel work (Marcos, 2026-11-24; updated 2026-12-03)

Only these models are allowed to build, debug, or review kernel work (CUDA, PTX, TMA, attention, MoE, quantize, allreduce, backend ops):

- Gemini: Carbon (`claude-antigravity--gem-4-carbon`), Neon (`claude-antigravity--gem-4-neon`) - use Neon for difficult kernel tasks
- GPT: Astra 6.2 (`claude-oai--6.2-astra`) or Sol 6.2 (`claude-oai--6.2-sol`)
- Muse: Muse Wonder Full 1.0 (`claude-muse--muse-wonder-full-1.0`)

NO OTHER MODEL IS EVER ALLOWED TO WORK ON KERNELS (never any Claude model including Opus 5.5, never Fable 5.2, never Grok 4.7, never Sonnet/Haiku/Flash/etc.).
