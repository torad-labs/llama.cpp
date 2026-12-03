#!/usr/bin/env python3
"""Serve Inkling 2 Small on four cards from a local abliterated pack; --dry-run prints JSON without starting a model."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "models/templates/thinkingmachines-Inkling-2-Small.jinja"
TEMPLATE_SHA256 = "e9cfd8e75d1272633c2e72b3cc76e99567e2bc8912b960483aed483ad35d54c7"
# The settings search.py kept for each profile: launcher options and variables of tunables.toml
TUNED = Path(__file__).with_name("tuned.json")

# The GLM launcher's start-up: the same asset check, dry run, file checks, overrides removed and --prompt-chunk probe
_spec = importlib.util.spec_from_file_location("glm53_serve", ROOT / "scripts/glm53/serve.py")
glm53 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(glm53)
own_path = glm53.own_path
execution_environment = glm53.execution_environment

# The packs are converted from the pinned abliterated revision (docs/torad/research/inkling-2-small/09-abliterated-target.md),
# and each name carries that revision and its recipe so no file can pass for a stock build of the same bit width.
SOURCE = "Inkling-2-Small-abliterated-e4853745"
PACKS = ROOT / "models" / SOURCE
MMPROJ = f"mmproj-{SOURCE}-F16.gguf"
DRAFT = f"{SOURCE}-Q3_K_M-DSpark-BF16-tuned.gguf"

SLOTS = 23
SLOT_CONTEXT = 262144
CODING_SLOT_CONTEXT = 294912  # Shared by prompt, reasoning, tool history and generated text.
BATCH_SIZE = 2048
DRAFT_UBATCH_SIZE = 256
MAX_SLOTS = 256  # the engine's sequence limit (LLAMA_MAX_SEQ)
DEVICES = ("CUDA0", "CUDA1", "CUDA2", "CUDA3")
# Pool for a draft parked whole on one card, by target KV type. It keeps about 6 GiB free on that card beside
# the draft weights and its n_ctx-sized KV, estimated from the full pool's 97,258 of 97,887 MiB on CUDA3.
SINGLE_DEVICE_DRAFT_CONTEXT = {"q8_0": 2097152, "f16": 1310720}
# The one serving configuration for the ablated model on four RTX PRO 6000 cards. Every variant tested
# against it lost or was an experiment, and their settings are recorded here so nothing is re-derived:
#   stock decode order (all switches off): 289.6/290.7 tok/s in the 2026-11-21 six-arm window, 292.0 in the
#     2026-11-22 arms - the combined profile beat it by +45.7% (425.6 tok/s, p99 92.5 -> 65.1 ms).
#   query-first attention +26.8% and compact greedy +11.5% over the stock control, each alone
#     (reports/inkling2-tensor4-implementation.md); the shared few-row quantize +0.75% on the serving arm
#     (fast 425.61 vs fast-legacyq8 422.44, 2026-11-22 arms). --no-query-first-decode / --no-compact-greedy /
#     GGML_CUDA_MMVQ_FEW_SHARED_Q8_1_LEGACY=1 restore the stock behavior; the parity capture remains pending
#     (reports/inkling2-tensor4-capture).
#   --expert-row-limit 32: +1.9% in one 2026-11-19 trial, -0.3% in the 2026-11-22 arms - not adopted.
#   GGML_CUDA_AR_GATHER_BLOCKS 4: -1.4% (default 8 stands; 16 pending).
#   greedy DSpark drafts: probabilistic drafting with rejection, lossless at temperature 1.0, read 463.35 against
#     406.02 tok/s at 23x64k (+14.1%, median stream 35.0 vs 26.2), +11.1% at 1x4k and +10.2% at 23x4k (4x RTX PRO 6000,
#     35fa1d883). The engine drafts this way for an Inkling 2 DSpark draft by default; --draft-sampling greedy restores it.
#   Former profiles, removed 2026-11-22 (restore from git history if a test needs them):
#     tensor-4-draft    context 1572864, the DSpark drafter's reduced-pool layout; draft measured -23% at 23 clients.
#     tensor-4-capacity {SOURCE}-IQ3_XXS-imatrix.gguf, q8_0 KV, context SLOTS*SLOT_CONTEXT - the capacity tier.
#     tensor-4-quality  {SOURCE}-Q4_K_M-imatrix.gguf, f16 KV, context 2*SLOT_CONTEXT - a two-session quality box.
PROFILES = {
    "tensor-4": {"pack": f"{SOURCE}-Q3_K_M-imatrix.gguf", "mmproj": "mmproj-F16.gguf",
                 "draft": True, "draft_sampling": "probabilistic", "draft_depth": 7, "draft_adaptive": False,
                 "context": 6029312, "slot_context": CODING_SLOT_CONTEXT, "kv": "q4_0", "kv_mixed": True, "swa_kv": "q8_0",
                 "cache_ram": 262144, "keep_graphs": 64, "keep_prompt_graphs": True, "prompt_shapes": 32,
                 # v11 sweep (reports/inkling2-v11-host-and-ubatch): target ub2048 beat ub256 300.48 vs 217.59 tok/s warm23 e2e,
                 # both with 64 kept graphs. The draft keeps its own 256-row ubatch.
                 "ubatch_size": BATCH_SIZE,
                 # Prompt tokens beside decode match the 256-row retained prompt shape: in the v4 4-card run the
                 # 1024-token mixed steps took 260 ms to 1.41 s and stalled every decoding stream
                 # (reports/inkling2-4card-v4-combined-toks.md). A prompt read alone still fills -b 2048.
                 "prompt_step": 256,
                 "checkpoint_every": 32768, "checkpoint_rows": 2, "checkpoint_ram": 16384,
                 "expert_row_limit": 23, "expert_layout": "rotated", "bucket_prefill_kv": True,
                 "stable_prefill": False, "sort_expert_rows": True,
                 "prefix_copy": True, "mean_mask_decode": True,
                 "reduction_route": "host", "reduction_wire": "q8", "host_owner_rows": False,
                 "query_first_decode": True, "compact_greedy": True,
                 "kv_runs": True, "packed_prefill": True, "f32_few": True, "moe_fuse": True,
                 "mmq_tma": True, "l2_persist": True, "l2_expert_warm": True,
                 "router_bake": True, "moe_route_gate": True, "ar_copy_capture": True},
}


def expert_row_limit(value):
    return value if value == "auto" else int(value)


def draft_devices(value):
    """all, or distinct names from CUDA0..CUDA3 joined by commas; returned as the engine's comma list."""
    names = list(DEVICES) if value == "all" else value.split(",")
    if not all(name in DEVICES for name in names) or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"{value!r} is not all or distinct names from {', '.join(DEVICES)}")
    return ",".join(names)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="tensor-4",
                        help="Pack, pool and KV type on four cards with one shared pool (default: tensor-4)")
    parser.add_argument("--packs", type=Path, default=PACKS,
                        help="Folder holding the converted packs under their recipe names (default: models/" + SOURCE + ")")
    parser.add_argument("--model", type=Path, help="A local GGUF in place of the profile's pack")
    parser.add_argument("--draft", action=argparse.BooleanOptionalAction,
                        help="Use the paired native DSpark draft (tensor-4 default: on when serving the profile pack; "
                             "also applies the draft layout: full pool across all cards)")
    parser.add_argument("--draft-layout", action=argparse.BooleanOptionalAction,
                        help="Apply the draft layout without a draft: the matched control of a draft A/B")
    parser.add_argument("--draft-model", type=Path, help="An explicit Inkling DSpark GGUF with its own vocabulary tensors")
    parser.add_argument("--draft-depth", type=int, choices=range(1, 8),
                        help="Maximum DSpark proposals per verification (default: 7)")
    parser.add_argument("--draft-adaptive", action=argparse.BooleanOptionalAction,
                        help="Adapt DSpark batch draft depth from live acceptance and round time (default: off)")
    parser.add_argument("--draft-sampling", choices=["probabilistic", "greedy"],
                        help="probabilistic samples the draft at the request's temperature and verifies by rejection; "
                             "greedy proposes the draft's first choice and verifies by matching (default: probabilistic)")
    parser.add_argument("--draft-device", type=draft_devices, default=",".join(DEVICES),
                        help="Devices for the draft model: all, a comma list of CUDA0..CUDA3, or one card, which "
                             "shrinks the pool to leave it headroom (default: CUDA0,CUDA1,CUDA2,CUDA3)")
    parser.add_argument("--dspark-trim-block", action=argparse.BooleanOptionalAction,
                        help="Trim DSpark draft blocks to n_max + 1 rows when drafting (default: enabled)")
    parser.add_argument("--mmproj", type=Path, help="A local vision projector in place of the packs' F16 one")
    parser.add_argument("--text-only", action="store_true", help="Load no vision projector")
    parser.add_argument("--server", type=Path, default=ROOT / "build/bin/llama-server",
                        help="llama-server from this fork, with matching libraries beside it")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8103)
    parser.add_argument("--log-verbosity", type=int, choices=range(6), help="Server log level (4 includes model and buffer placement)")
    parser.add_argument("--slots", type=int, help=f"Sessions sharing the pool, 1..{MAX_SLOTS} (default: {SLOTS})")
    parser.add_argument("--context", type=int, help="Tokens in the shared pool (default: the profile's)")
    parser.add_argument("--slot-context", type=int,
                        help=f"Maximum input plus generation per session (tensor-4: {CODING_SLOT_CONTEXT}, other profiles: {SLOT_CONTEXT})")
    parser.add_argument("--kv-cache", choices=["f16", "q8_0", "f8_e4m3", "q4_0"],
                        help="Global-layer KV cache type (default: the profile's). q8_0 and f8_e4m3 are one byte a value and "
                             "turn on the one-byte relative decode; q4_0 turns on the q4_0 relative decode")
    parser.add_argument("--swa-kv-cache", choices=["f16", "q8_0"],
                        help="Override K and V precision in sliding-window layers (default: follow --kv-cache)")
    parser.add_argument("--kv-mixed", action=argparse.BooleanOptionalAction,
                        help="Keep each session's newest --kv-mixed-hot global cells in an F16 ring beside the --kv-cache "
                             "store, which then holds only the cold cells' precision (needs a q8_0, f8_e4m3 or q4_0 --kv-cache; default off)")
    parser.add_argument("--kv-mixed-hot", type=int, metavar="CELLS",
                        help="Newest positions a session keeps in F16 with --kv-mixed, 64..65536 (engine default: 1024, "
                             "where the relative bias ends); the ring holds this times --slots rows a layer")
    parser.add_argument("--attn-mask-bits", action=argparse.BooleanOptionalAction, default=True,
                        help="Use a one-bit mask for supported flash attention paths (default: enabled)")
    parser.add_argument("--bucket-prefill-kv", action=argparse.BooleanOptionalAction,
                        help="Round the global F16 attention span to 8192 cells for single-reader prefill above 32k (enabled in tensor-4)")
    parser.add_argument("--stable-prefill", action=argparse.BooleanOptionalAction,
                        help="Use FP32 tensor-core accumulation and logical key order for eligible Blackwell prefills")
    parser.add_argument("--sort-expert-rows", action=argparse.BooleanOptionalAction,
                        help="Group the 23-token batch by expert for eligible Blackwell Q3_K and Q4_K projections")
    parser.add_argument("--slot-save-path", type=Path, help="Directory for explicit server slot save/restore requests")
    parser.add_argument("--prefix-bundle", type=Path,
                        help="Verified shared-prefix KV bundle directory (doc 19); pins checked against pack/template/KV before launch")
    parser.add_argument("--mean-mask-decode", action=argparse.BooleanOptionalAction,
                        help="Try grouped SM120 F16 global attention for 23 decoding sessions with low average KV visibility")
    parser.add_argument("--query-first-decode", action=argparse.BooleanOptionalAction,
                        help="Order the 23 low-mean decode queries before the KV partitions so one prefix tile serves them all "
                             "(tensor-4 default; bit-identical operator output, parity at the server level not yet captured)")
    parser.add_argument("--compact-greedy", action=argparse.BooleanOptionalAction,
                        help="Read back a short candidate list instead of the whole vocabulary for greedy rows "
                             "(tensor-4 default; neutral greedy chains with static exclusions only)")
    parser.add_argument("--reference-sinks", action="store_true",
                        help="Use the padded, shifted relative-position table for comparison with the original attention")
    parser.add_argument("--ubatch-size", "-ub", type=int,
                        help=f"Maximum target tokens in one physical microbatch (1..{BATCH_SIZE}, default: the profile's, {BATCH_SIZE}); "
                             f"the draft keeps its own {DRAFT_UBATCH_SIZE}")
    parser.add_argument("--keep-graphs", "--kept-graphs", type=int, metavar="N",
                        help="Keep up to N scheduler graphs (0..256; 0 disables, tensor-4 default: 64) and reuse matching "
                             "batch shapes across sessions with fixed convolution rows.")
    parser.add_argument("--expert-row-limit", type=expert_row_limit, metavar="N|auto",
                        help="Try the SM120 Q3_K/Q4_K/Q5_K routed matrix-vector kernel up to N rows (8..32); "
                             "auto uses the engine's dispatch (tensor-4: 23, otherwise auto)")
    parser.add_argument("--expert-layout", choices=["auto", "contiguous", "rotated"],
                        help="Four-card MoE expert split layout: rotated (two-bank C1 K-split), contiguous (whole "
                             "experts), or auto (engine default; tensor-4 default: rotated)")
    parser.add_argument("--ledger", action="store_true",
                        help="Enable the engine profiling ledger (GGML_LEDGER=1; default off)")
    parser.add_argument("--ledger-file", type=Path, metavar="PATH",
                        help="Write the engine profiling ledger snapshot to PATH on exit (implies --ledger)")
    parser.add_argument("--cache-ram", type=int, metavar="MIB",
                        help="RAM budget for displaced sessions and their checkpoints, in MiB. By default idle sessions stay "
                             "resident until a slot is reused or KV is needed (tensor-4: 262144, otherwise 32768; -1 removes the byte "
                             "limit, 0 disables the cache)")
    parser.add_argument("--prefix-cache-pins", type=int, metavar="N",
                        help="Keep up to N shared prefixes in the host prompt cache (default: 0, off)")
    parser.add_argument("--slot-idle-offload", type=int, metavar="SECONDS",
                        help="Move idle sessions to the host prompt cache after SECONDS (default: 0, off)")
    parser.add_argument("--prefix-copy", action=argparse.BooleanOptionalAction,
                        help="Reuse matching KV cells across sessions, including simultaneous text requests with a long common prefix")
    parser.add_argument("--ctx-checkpoints", type=int, metavar="N",
                        help="Maximum rollback checkpoints per slot, also retained in RAM snapshots (engine default: 32)")
    parser.add_argument("--checkpoint-every", type=int, metavar="N",
                        help="Also save a checkpoint every N prompt tokens and at a fork (tensor-4: 32768, engine default: 0, off)")
    parser.add_argument("--checkpoint-rows", type=int, metavar="N",
                        help="Spare device staging windows for async SWA+recurrent checkpoints, 0..64 (tensor-4: 2, 0 disables)")
    parser.add_argument("--checkpoint-ram", type=int, metavar="MIB",
                        help="Live slot checkpoint host RAM cap in MiB (tensor-4: 16384, 0 removes cap)")
    parser.add_argument("--kv-runs", action=argparse.BooleanOptionalAction,
                        help="Enable run-addressed global decode and shared-prefix read-once (tensor-4 default: on)")
    parser.add_argument("--packed-prefill", action=argparse.BooleanOptionalAction,
                        help="Enable GQA-6x packed relative prefill (tensor-4 default: on)")
    parser.add_argument("--f32-few", action=argparse.BooleanOptionalAction,
                        help="Enable custom F32 few-column kernels for router and relative bias table (tensor-4 default: on)")
    parser.add_argument("--moe-fuse", action=argparse.BooleanOptionalAction,
                        help="Enable fused MoE router+SITU+weighted-sum decode chain (tensor-4 default: on)")
    parser.add_argument("--mmq-tma", action=argparse.BooleanOptionalAction,
                        help="Enable SM120 TMA tile MMQ kernel for K-quant projections (tensor-4 default: on)")
    parser.add_argument("--l2-persist", action=argparse.BooleanOptionalAction,
                        help="Pin hot Inkling 2 conv-state rings in persisting L2 on large-L2 cards (tensor-4 default: on)")
    parser.add_argument("--l2-expert-warm", action=argparse.BooleanOptionalAction,
                        help="Warm routed expert weight tiles into L2 after router selection (tensor-4 default: on)")
    parser.add_argument("--router-bake", action=argparse.BooleanOptionalAction,
                        help="Bake paired block signs into Inkling 2 F32 router weights (tensor-4 default: on)")
    parser.add_argument("--moe-route-gate", action=argparse.BooleanOptionalAction,
                        help="Count prompt routes once and skip empty experts on Blackwell MMQ tiles (tensor-4 default: on)")
    parser.add_argument("--ar-copy-capture", action=argparse.BooleanOptionalAction,
                        help="Enable copy-engine whole-step CUDA graph capture with device-side pacing on host route (tensor-4 default: on)")
    parser.add_argument("--keep-prompt-graphs", action=argparse.BooleanOptionalAction,
                        help="Retain repeated prompt-shaped graphs in shared buffers when keep-graphs > 0 (tensor-4 default: on)")
    parser.add_argument("--prompt-shapes", type=int, choices=[0, 1, 2, 4, 8, 16, 32], metavar="ROWS",
                        help="Read prompts apart from decode replies in reusable power-of-two ubatches, whole up to ROWS rows "
                             "(tensor-4 default: 32; 0 or --no-prompt-shapes turns it off)")
    parser.add_argument("--no-prompt-shapes", dest="prompt_shapes", action="store_const", const=0,
                        help="Read prompts beside replies in ubatches of any length")
    parser.add_argument("--prompt-shape-rows", type=int, choices=[64, 128, 256, 512, 1024, 2048], metavar="ROWS",
                        help="Largest power-of-two prompt ubatch with --prompt-shapes (default: 256)")
    for direction in ("save", "restore"):
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument(f"--{direction}-async", dest=f"{direction}_async", action="store_true", default=None,
                          help=f"Allow KV copies for slot exchanges to {direction} in the background (default)")
        mode.add_argument(f"--{direction}-sync", dest=f"{direction}_async", action="store_false",
                          help=f"Wait for all slot-exchange copies on the server thread during {direction}")
    parser.add_argument("--prompt-step", type=int,
                        help="Prompt tokens per step beside generation (tensor-4: 256, otherwise 1024, GLM's first read; "
                             "0 removes the cap)")
    parser.add_argument("--prompt-chunk", type=int,
                        help="Prompt tokens per chunk passed to llama-server (default: 128)")
    parser.add_argument("--prompt-step-ms", type=int, metavar="MS",
                        help="The time a step's prompt tokens may take beside replies; the server sets their count from "
                             "its last steps, up to --prompt-step (opt-in: not read for Inkling)")
    parser.add_argument("--nccl-sliced-gather", action="store_true",
                        help="Gather contiguous channel shards with native NCCL on the engine route")
    parser.add_argument("--host-owner-rows", action=argparse.BooleanOptionalAction,
                        help="On a BF16 host route, receive only the local convolution channels for 23-row TP4 decode")
    parser.add_argument("--reduction-wire", choices=["bf16", "q8"],
                        help="What a card's share of a reduction crosses as (tensor-4 default: q8)")
    parser.add_argument("--reduction-route", choices=["host", "host-sliced", "engine"],
                        help="host sends reductions on the copy engines through host memory, the route GLM Tensor 4 "
                             "read fastest on rented hosts. host-sliced stages only owned gather values. engine uses the routes it probes (tensor-4: host, otherwise host)")
    parser.add_argument("--tuned", type=Path, default=TUNED,
                        help="Settings a search kept, by profile; an option given here wins (default: tuned.json beside this file)")
    parser.add_argument("--dry-run", action="store_true")
    argv = sys.argv[1:] if argv is None else list(argv)
    cli_args = parser.parse_args(argv)
    explicit = {k for k, v in vars(cli_args).items() if v is not None and k != "reference_sinks"}
    if cli_args.reference_sinks:
        explicit.add("reference_sinks")
    text = cli_args.tuned.read_text() if cli_args.tuned.exists() else ""
    tuned = json.loads(text).get(cli_args.profile, {}) if text.strip() else {}
    # The search's options go first, so the same option on the command line replaces them
    args = parser.parse_args([word for name, value in tuned.items() if name.startswith("--") and name not in GRAPH_OPTIONS
                              for word in option_words(name, value)] + argv)
    args.explicit = explicit
    args.tuned_env = {name: value for name, value in tuned.items() if not name.startswith("--") and name not in GRAPH_ENV}
    profile = PROFILES[args.profile]
    args.keep_graphs, args.meta_graphs = graph_count(cli_args.keep_graphs, tuned, profile)
    for key, fallback in (("cache_ram", 32768), ("prefix_copy", False), ("save_async", True), ("restore_async", True),
                          ("mean_mask_decode", True), ("reduction_route", "host"),
                          ("reduction_wire", "q8"), ("draft_sampling", "probabilistic"), ("draft_depth", 3), ("draft_adaptive", False), ("dspark_trim_block", True),
                          ("checkpoint_every", None), ("checkpoint_rows", 0), ("checkpoint_ram", 0),
                          ("keep_prompt_graphs", False), ("prompt_shapes", None),
                          ("expert_row_limit", None), ("expert_layout", "rotated"), ("bucket_prefill_kv", True),
                          ("stable_prefill", False), ("sort_expert_rows", True), ("query_first_decode", True),
                          ("compact_greedy", True), ("kv_runs", True), ("packed_prefill", True),
                          ("f32_few", True), ("moe_fuse", True), ("mmq_tma", True),
                          ("l2_persist", True), ("l2_expert_warm", True),
                          ("router_bake", True), ("moe_route_gate", True),
                          ("ar_copy_capture", True), ("prompt_step", 256), ("prompt_chunk", 128)):
        if getattr(args, key) is None:
            setattr(args, key, profile.get(key, fallback))
    if args.draft is None and args.model is None:
        args.draft = profile.get("draft", False)
    args.kv_mixed_explicit = args.kv_mixed is not None
    if args.kv_mixed is None:
        args.kv_mixed = profile.get("kv_mixed", False) and (args.kv_cache is None or args.kv_cache in ("q8_0", "f8_e4m3", "q4_0"))
    if args.prompt_shapes == 0:
        args.prompt_shapes = None
    if args.expert_row_limit == "auto":
        args.expert_row_limit = None
    if args.host_owner_rows is None:
        args.host_owner_rows = (profile.get("host_owner_rows", False) and args.reduction_route == profile["reduction_route"]
                                and args.reduction_wire == "bf16")
    return args


GRAPH_OPTIONS = ("--keep-graphs", "--kept-graphs")
GRAPH_ENV = ("LLAMA_GRAPH_SLOTS", "GGML_META_CAPTURE_GRAPHS")
ENGINE_GRAPHS, ENGINE_META_GRAPHS = 64, 78  # the engine's Inkling 2 defaults (common/common.cpp) when neither variable is set
MAX_GRAPHS = 1024  # the engine's cap for LLAMA_GRAPH_SLOTS and GGML_META_CAPTURE_GRAPHS (tunables.toml)


def saved_int(name, value, low, high):
    """A saved setting as an integer in low..high, or None with a warning. Only an int or a string of digits counts."""
    if isinstance(value, int) and not isinstance(value, bool):
        number = value
    elif isinstance(value, str) and re.fullmatch(r"-?[0-9]+", value.strip()):
        number = int(value)
    else:
        number = None
    if number is None or not low <= number <= high:
        print(f"serve.py: ignoring saved {name}={value!r}: not an integer in {low}..{high}", file=sys.stderr)
        return None
    return number


def graph_count(cli, tuned, profile):
    """Kept graphs and a saved meta capture count or None: CLI, saved option, saved env, profile, engine default.
    A saved value means what the same option means: 0 turns graph reuse off."""
    if cli is not None:
        return cli, None
    for name in GRAPH_OPTIONS:
        if name in tuned and (count := saved_int(name, tuned[name], 0, MAX_GRAPHS)) is not None:
            return count, None
    if "LLAMA_GRAPH_SLOTS" in tuned and (count := saved_int("LLAMA_GRAPH_SLOTS", tuned["LLAMA_GRAPH_SLOTS"], 0, MAX_GRAPHS)) is not None:
        meta = tuned.get("GGML_META_CAPTURE_GRAPHS")
        # the meta count the search measured beside this count
        return count, saved_int("GGML_META_CAPTURE_GRAPHS", meta, 2, sys.maxsize) if meta is not None and count > 0 else None
    return profile.get("keep_graphs", ENGINE_GRAPHS), None


def option_words(name, value):
    """A setting as launcher words; on and off are the two forms of a switch."""
    return [name] if value == "on" else ["--no-" + name[2:]] if value == "off" else [name, value]


def make_plan(args):
    profile = PROFILES[args.profile]
    if args.draft_model is not None and args.draft is False:
        raise ValueError("draft-model cannot be combined with --no-draft")
    draft = args.draft_model
    if draft is None and args.draft:
        if args.model is not None:
            raise ValueError("a draft for a different target requires --draft-model")
        draft = args.packs / DRAFT
    if args.draft_adaptive and draft is None:
        raise ValueError("draft-adaptive requires a draft")
    draft_layout = draft is not None or args.draft_layout
    kv = args.kv_cache or (profile["kv"] if draft_layout and profile["kv"] in ("q8_0", "f8_e4m3", "q4_0") else ("q8_0" if draft_layout else profile["kv"]))
    swa_kv = args.swa_kv_cache if args.swa_kv_cache is not None else profile.get("swa_kv")
    slots = args.slots if args.slots is not None else SLOTS
    # A draft split across cards keeps the full pool; one parked on a single card needs room beside it there.
    # f8_e4m3 and q4_0 are no larger than q8_0, so the q8_0 entry fits them too.
    # Explicit F16 with keep_prompt_graphs exceeded CUDA0 VRAM at 3,014,656 cells (61 MiB free, 34x/step no_memory on
    # Nov 25 4x RTX PRO 6000 S), so default F16 context trims 256K cells (~2 GiB/card) when --context is omitted.
    one_card = draft_layout and "," not in args.draft_device
    if one_card:
        default_context = SINGLE_DEVICE_DRAFT_CONTEXT.get(kv, SINGLE_DEVICE_DRAFT_CONTEXT["q8_0"])
    elif kv == "f16" and args.keep_prompt_graphs:
        default_context = 2752512
    elif kv in ("f8_e4m3", "q8_0", "f16"):
        default_context = 3014656
    else:
        default_context = profile["context"]
    context = args.context if args.context is not None else default_context
    slot_context = args.slot_context if args.slot_context is not None else profile.get("slot_context", SLOT_CONTEXT)
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be 1..65535")
    if not 1 <= slots <= MAX_SLOTS:
        raise ValueError(f"slots must be 1..{MAX_SLOTS}")
    ubatch_size = args.ubatch_size
    if ubatch_size is None:
        ubatch_size = profile.get("ubatch_size", BATCH_SIZE)
    if not 1 <= ubatch_size <= BATCH_SIZE:
        raise ValueError(f"ubatch-size must be 1..{BATCH_SIZE}")
    if "keep_graphs" in args.explicit and not 0 <= args.keep_graphs <= 256:
        raise ValueError("keep-graphs must be 0..256")
    if not 0 <= args.checkpoint_rows <= 64:
        raise ValueError("checkpoint-rows must be 0..64")
    if args.checkpoint_ram < 0 or args.checkpoint_ram > 1048576:
        raise ValueError("checkpoint-ram must be 0..1048576")
    if args.prompt_shape_rows is not None and not args.prompt_shapes:
        raise ValueError("prompt-shape-rows requires --prompt-shapes")
    if args.expert_row_limit is not None and not 8 <= args.expert_row_limit <= 32:
        raise ValueError("expert-row-limit must be 8..32")
    if not 256 <= slot_context < context:
        raise ValueError("slot-context is from 256 tokens to under the context")
    if args.prompt_step < 0 or args.prompt_step_ms is not None and args.prompt_step_ms < 1:
        raise ValueError("prompt-step must be nonnegative and prompt-step-ms 1 or more")
    if args.prompt_chunk < 1:
        raise ValueError("prompt-chunk must be 1 or more")
    if args.cache_ram < -1:
        raise ValueError("cache-ram is a size in MiB (-1: no limit)")
    if args.prefix_cache_pins is not None and args.prefix_cache_pins < 0:
        raise ValueError("prefix-cache-pins must be nonnegative")
    if args.slot_idle_offload is not None and args.slot_idle_offload < 0:
        raise ValueError("slot-idle-offload must be nonnegative")
    if args.ctx_checkpoints is not None and args.ctx_checkpoints < 0:
        raise ValueError("ctx-checkpoints must be nonnegative")
    if args.checkpoint_every is not None and args.checkpoint_every < 0:
        raise ValueError("checkpoint-every must be nonnegative")
    if args.kv_mixed and kv not in ("q8_0", "f8_e4m3", "q4_0"):
        raise ValueError(f"kv-mixed keeps cold cells in --kv-cache, which is {kv}: pick q8_0, f8_e4m3 or q4_0")
    if args.kv_mixed_hot is not None and not args.kv_mixed:
        raise ValueError("kv-mixed-hot requires --kv-mixed")
    if args.kv_mixed_hot is not None and not 64 <= args.kv_mixed_hot <= 65536:
        raise ValueError("kv-mixed-hot must be 64..65536")
    if args.text_only and args.mmproj:
        raise ValueError("text-only loads no projector, so it takes no --mmproj")
    if not args.host or any(char in args.host for char in "\n\r\0"):
        raise ValueError("host must be a nonempty address without control characters")
    server = args.server.expanduser().resolve()
    model = own_path(args.model) if args.model else own_path(args.packs / profile["pack"])
    argv = [str(server), "-m", model]
    if not args.text_only:
        argv += ["--mmproj", own_path(args.mmproj) if args.mmproj else own_path(args.packs / profile.get("mmproj", MMPROJ))]
    # Attention splits by heads (2 KV heads a card), so the caches split with them and are never mirrored
    argv += ["-ngl", "99", "-sm", "tensor", "-ts", "1,1,1,1", "--jinja", "-fa", "on", "--poll", "0",
             "--cache-type-k", kv, "--cache-type-v", kv,
             "-b", str(BATCH_SIZE), "-ub", str(ubatch_size), "--prompt-step", str(args.prompt_step),
             "--prompt-chunk", str(args.prompt_chunk)]
    if args.prompt_step_ms is not None:
        argv += ["--prompt-step-ms", str(args.prompt_step_ms)]
    if args.attn_mask_bits:
        argv += ["--attn-mask-bits"]
    else:
        argv += ["--no-attn-mask-bits"]
    if swa_kv:
        argv += ["--cache-type-k-swa", swa_kv, "--cache-type-v-swa", swa_kv]
    # The model card's sampling defaults; reasoning effort is left to the template's default of high
    argv += ["--temp", "1.0", "--top-p", "1.0", "--top-k", "0", "--min-p", "0.0",
             "--alias", Path(profile["pack"]).stem, "--chat-template-file", str(TEMPLATE),
             "-c", str(context), "-np", str(slots), "--kv-unified",
             "--cache-ram", str(args.cache_ram), "--no-cache-idle-slots",
             "--metrics", "--host", args.host, "--port", str(args.port), "--log-timestamps"]
    if args.prefix_cache_pins is not None:
        argv += ["--prefix-cache-pins", str(args.prefix_cache_pins)]
    if args.slot_idle_offload is not None:
        argv += ["--slot-idle-offload", str(args.slot_idle_offload)]
    if args.ctx_checkpoints is not None:
        argv += ["--ctx-checkpoints", str(args.ctx_checkpoints)]
    if args.log_verbosity is not None:
        argv += ["--log-verbosity", str(args.log_verbosity)]
    if args.checkpoint_every is not None:
        argv += ["--checkpoint-every", str(args.checkpoint_every)]
    if draft is not None:
        argv += ["--spec-type", "draft-dspark", "--spec-draft-model", own_path(draft),
                 "--spec-draft-n-max", str(args.draft_depth), "--spec-draft-n-min", "1",
                 "--spec-draft-p-min", "0", "--spec-draft-sampling", args.draft_sampling,
                 "--spec-draft-device", args.draft_device, "--spec-draft-ngl", "99",
                 "--spec-draft-ubatch", str(DRAFT_UBATCH_SIZE),
                 "--spec-draft-type-k", "q8_0", "--spec-draft-type-v", "q8_0"]
        if "," in args.draft_device:
            argv += ["--spec-draft-split-mode", "tensor"]
        if args.draft_adaptive:
            argv += ["--spec-draft-dspark-adaptive"]
    env = {
        **args.tuned_env,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        # A session ends at slot-context tokens, and the graph reserved at load is sized for sessions that long
        "LLAMA_KV_SEQ_CELLS": str(slot_context),
        "LD_LIBRARY_PATH": str(server.parent),
    }
    slot_save_path = args.slot_save_path
    if args.prefix_bundle is not None:
        import importlib.util
        pa_path = Path(__file__).resolve().parent / "prefix_artifact.py"
        spec = importlib.util.spec_from_file_location("inkling2_prefix_artifact", pa_path)
        assert spec is not None and spec.loader is not None
        prefix_artifact = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prefix_artifact)
        bundle_dir = args.prefix_bundle.expanduser().resolve()
        try:
            _, reasons = prefix_artifact.verify_bundle(
                bundle_dir,
                pack_name=Path(model).name,
                template_sha256=TEMPLATE_SHA256,
                kv_type=kv,
                swa_kv_type=swa_kv or kv,
                max_pool_cells=context,
            )
        except prefix_artifact.ArtifactError as exc:
            raise ValueError(f"prefix-bundle invalid: {exc}") from exc
        if reasons:
            raise ValueError("prefix-bundle pin mismatch: " + "; ".join(reasons))
        if slot_save_path is None:
            slot_save_path = bundle_dir
    if slot_save_path:
        argv += ["--slot-save-path", str(slot_save_path.resolve())]
    def set_default_on(key, enabled, flag):
        if enabled:
            if flag in args.explicit:
                env.pop(key, None)
        else:
            env[key] = "0"

    set_default_on("LLAMA_SLOT_PREFIX_COPY", args.prefix_copy, "prefix_copy")
    if args.cache_ram != 0:
        set_default_on("LLAMA_STATE_SAVE_ASYNC", args.save_async, "save_async")
        set_default_on("LLAMA_STATE_RESTORE_ASYNC", args.restore_async, "restore_async")

    set_default_on("LLAMA_INKLING2_BUCKET_PREFILL_KV", args.bucket_prefill_kv, "bucket_prefill_kv")
    if args.stable_prefill:
        env["GGML_CUDA_FATTN_REL_PREFILL_F32"] = "1"
    elif "stable_prefill" in args.explicit:
        env.pop("GGML_CUDA_FATTN_REL_PREFILL_F32", None)
    set_default_on("GGML_CUDA_MMVQ_EXPERT_SORT_23", args.sort_expert_rows, "sort_expert_rows")
    set_default_on("LLAMA_INKLING2_MEAN_MASK_DECODE", args.mean_mask_decode, "mean_mask_decode")
    set_default_on("GGML_CUDA_FATTN_REL_QUERY_FIRST", args.query_first_decode, "query_first_decode")
    set_default_on("LLAMA_INKLING2_COMPACT_GREEDY", args.compact_greedy, "compact_greedy")
    if args.reference_sinks:
        env["LLAMA_INKLING2_SHIFT_SINKS"] = "1"
    set_default_on("LLAMA_INKLING2_KV_RUNS", args.kv_runs, "kv_runs")
    set_default_on("GGML_CUDA_FATTN_REL_RUNS_SHARED", args.kv_runs, "kv_runs")
    set_default_on("GGML_CUDA_FATTN_REL_PACKED_PREFILL", args.packed_prefill, "packed_prefill")
    set_default_on("GGML_CUDA_F32_FEW", args.f32_few, "f32_few")
    set_default_on("GGML_CUDA_MOE_FUSE", args.moe_fuse and args.f32_few, "moe_fuse")
    set_default_on("GGML_CUDA_MMQ_TMA", args.mmq_tma, "mmq_tma")
    set_default_on("GGML_CUDA_INKLING2_L2_PERSIST", args.l2_persist, "l2_persist")
    set_default_on("GGML_CUDA_L2_EXPERT_WARM", args.l2_expert_warm, "l2_expert_warm")
    set_default_on("LLAMA_INKLING2_ROUTER_BAKE", args.router_bake, "router_bake")
    set_default_on("GGML_CUDA_MOE_ROUTE_GATE", args.moe_route_gate, "moe_route_gate")
    if draft is not None:
        set_default_on("LLAMA_DSPARK_TRIM_BLOCK", args.dspark_trim_block, "dspark_trim_block")
    if kv in ("q8_0", "f8_e4m3", "q4_0"):
        set_default_on("LLAMA_INKLING2_KV_MIXED", args.kv_mixed, "kv_mixed")
        if args.kv_mixed and args.kv_mixed_hot is not None:
            env["LLAMA_INKLING2_KV_MIXED_HOT"] = str(args.kv_mixed_hot)
    else:
        env.pop("LLAMA_INKLING2_KV_MIXED", None)
        env.pop("LLAMA_INKLING2_KV_MIXED_HOT", None)
    if args.keep_graphs > 0:
        prompt_headroom = 12 if args.keep_prompt_graphs else 4
        meta_graphs = min(args.meta_graphs or args.keep_graphs + prompt_headroom + args.checkpoint_rows, MAX_GRAPHS)
        if (args.keep_graphs, meta_graphs) != (ENGINE_GRAPHS, ENGINE_META_GRAPHS):
            env["LLAMA_GRAPH_SLOTS"] = str(args.keep_graphs)
            env["GGML_META_CAPTURE_GRAPHS"] = str(meta_graphs)
        set_default_on("LLAMA_GRAPH_PROMPT_KEPT", args.keep_prompt_graphs, "keep_prompt_graphs")
    else:
        env.update({"LLAMA_GRAPH_SLOTS": "3", "GGML_META_CAPTURE_GRAPHS": "4",
                    "LLAMA_RS_FIXED_ROWS": "0", "LLAMA_GRAPH_ANY_SEQS": "0",
                    "LLAMA_GRAPH_PROMPT_KEPT": "0"})
    if args.checkpoint_rows != 2:
        env["LLAMA_RS_STAGE_ROWS"] = str(args.checkpoint_rows)
    elif "checkpoint_rows" in args.explicit:
        env.pop("LLAMA_RS_STAGE_ROWS", None)
    if args.checkpoint_ram > 0:
        env["LLAMA_CHECKPOINT_RAM_MIB"] = str(args.checkpoint_ram)
    elif "checkpoint_ram" in args.explicit:
        env.pop("LLAMA_CHECKPOINT_RAM_MIB", None)
    # The engine reads prompt shapes and the q8 reduction wire for Inkling 2 by default, so only "off" is written
    if args.prompt_shapes:
        env.pop("LLAMA_PROMPT_SHAPES", None)
        if args.prompt_shapes != 32:
            env["LLAMA_PROMPT_SHAPE_SMALL"] = str(args.prompt_shapes)
        elif "prompt_shapes" in args.explicit:
            env.pop("LLAMA_PROMPT_SHAPE_SMALL", None)
        if args.prompt_shape_rows is not None:
            env["LLAMA_PROMPT_SHAPE_ROWS"] = str(args.prompt_shape_rows)
    else:
        env["LLAMA_PROMPT_SHAPES"] = "0"
        if "prompt_shapes" in args.explicit:
            env.pop("LLAMA_PROMPT_SHAPE_SMALL", None)
            env.pop("LLAMA_PROMPT_SHAPE_ROWS", None)
    if args.expert_row_limit is not None and args.expert_row_limit != 23:
        env["GGML_CUDA_MMVQ_KQUANT_MMID_MAX"] = str(args.expert_row_limit)
    elif "expert_row_limit" in args.explicit:
        env.pop("GGML_CUDA_MMVQ_KQUANT_MMID_MAX", None)
    env["LLAMA_INKLING2_EXPERT_LAYOUT"] = args.expert_layout
    if args.ledger or args.ledger_file is not None:
        env["GGML_LEDGER"] = "1"
        if args.ledger_file is not None:
            env["GGML_LEDGER_FILE"] = str(args.ledger_file.expanduser().resolve())
    if args.reduction_route in ("host", "host-sliced"):
        env.update({"GGML_CUDA_ALLREDUCE": "internal", "GGML_CUDA_AR_LL_MAX_BYTES": "0", "GGML_CUDA_AR_P2P_MAX_BYTES": "0",
                    "GGML_CUDA_AR_COPY_THRESHOLD": "1", "GGML_CUDA_AR_COPY_PEER": "0"})
        if "reduction_route" in args.explicit:
            env.pop("GGML_CUDA_NCCL_GATHER_SLICES", None)
            env.pop("LLAMA_INKLING2_GATHER_TRANSPOSE", None)
    elif "reduction_route" in args.explicit:
        for key in ("GGML_CUDA_ALLREDUCE", "GGML_CUDA_AR_LL_MAX_BYTES", "GGML_CUDA_AR_P2P_MAX_BYTES",
                    "GGML_CUDA_AR_COPY_THRESHOLD", "GGML_CUDA_AR_COPY_PEER", "GGML_CUDA_AR_GATHER_HOST_SLICES"):
            env.pop(key, None)
    set_default_on("GGML_CUDA_AR_COPY_ENGINE_CAPTURE", args.ar_copy_capture, "ar_copy_capture")
    if args.host_owner_rows:
        if args.reduction_route == "engine" or args.reduction_wire != "bf16":
            raise ValueError("host-owner-rows requires a BF16 host or host-sliced route")
        env["GGML_CUDA_AR_HOST_OWNER_ROWS"] = "1"
    elif "host_owner_rows" in args.explicit or args.reduction_route == "engine" or args.reduction_wire == "q8":
        env.pop("GGML_CUDA_AR_HOST_OWNER_ROWS", None)
    if args.nccl_sliced_gather:
        if args.reduction_route != "engine":
            raise ValueError("nccl-sliced-gather requires the engine route")
        env["GGML_CUDA_NCCL_GATHER_SLICES"] = "1"
        env["LLAMA_INKLING2_GATHER_TRANSPOSE"] = "1"
    if args.reduction_route == "host-sliced":
        env["GGML_CUDA_AR_GATHER_HOST_SLICES"] = "1"
    elif args.reduction_route == "host":
        env["GGML_CUDA_AR_GATHER_HOST_SLICES"] = "0"
    if args.reduction_wire == "q8":
        env.pop("GGML_CUDA_AR_WIRE_Q8", None)
        env.pop("GGML_CUDA_AR_GATHER_Q8", None)
    else:
        env["GGML_CUDA_AR_WIRE_Q8"] = "0"
        env["GGML_CUDA_AR_GATHER_Q8"] = "0"
    return argv, env


def main(args):
    argv, settings = make_plan(args)
    glm53.verify_assets({TEMPLATE: TEMPLATE_SHA256})
    paths = [("model", Path(argv[argv.index("-m") + 1]))]
    if "--mmproj" in argv:
        paths.append(("mmproj", Path(argv[argv.index("--mmproj") + 1])))
    if "--spec-draft-model" in argv:
        paths.append(("DSpark draft", Path(argv[argv.index("--spec-draft-model") + 1])))
    return glm53.launch(argv, settings, paths, args.dry_run)


if __name__ == "__main__":
    try:
        raise SystemExit(main(arguments()))
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
