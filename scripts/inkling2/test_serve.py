"""The Inkling launcher's profiles dry-run to pinned plans."""
import json
import os
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import serve

SERVER = str(serve.ROOT / "build/bin/llama-server")
PACKS = serve.ROOT / "models/Inkling-2-Small-abliterated-e4853745"
MMPROJ = str(PACKS / "mmproj-Inkling-2-Small-abliterated-e4853745-F16.gguf")
HOST_ROUTE = {"GGML_CUDA_ALLREDUCE": "internal", "GGML_CUDA_AR_LL_MAX_BYTES": "0", "GGML_CUDA_AR_P2P_MAX_BYTES": "0",
              "GGML_CUDA_AR_COPY_THRESHOLD": "1", "GGML_CUDA_AR_COPY_PEER": "0",
              "GGML_CUDA_AR_GATHER_HOST_SLICES": "0"}
ENV = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1,2,3", "LLAMA_KV_SEQ_CELLS": "262144",
       "LD_LIBRARY_PATH": str(serve.ROOT / "build/bin"), **HOST_ROUTE}
# The q8 reduction wire, prompt shapes and 64 kept graphs (78 meta captures) are the engine's own Inkling 2 defaults
# (common/common.cpp), so the plan does not repeat them
TENSOR4_ENV = {**ENV, "LLAMA_KV_SEQ_CELLS": "294912",
               "LLAMA_INKLING2_EXPERT_LAYOUT": "rotated", "LLAMA_CHECKPOINT_RAM_MIB": "16384"}
ENGINE_DEFAULTS = ("GGML_CUDA_AR_WIRE_Q8", "GGML_CUDA_AR_GATHER_Q8", "LLAMA_PROMPT_SHAPES", "LLAMA_GRAPH_SLOTS",
                   "GGML_META_CAPTURE_GRAPHS")


def pinned(pack, kv, context, cache_ram="32768", projector=MMPROJ, swa_kv="q8_0", prompt_step="256",
           ubatch="2048", draft=None, draft_sampling="probabilistic"):
    argv = [SERVER, "-m", str(PACKS / (pack + ".gguf")), "--mmproj", projector,
            "-ngl", "99", "-sm", "tensor", "-ts", "1,1,1,1", "--jinja", "-fa", "on", "--poll", "0",
            "--cache-type-k", kv, "--cache-type-v", kv,
            "-b", "2048", "-ub", ubatch, "--prompt-step", prompt_step, "--prompt-chunk", "128", "--attn-mask-bits"]
    if swa_kv:
        argv += ["--cache-type-k-swa", swa_kv, "--cache-type-v-swa", swa_kv]
    argv += ["--temp", "1.0", "--top-p", "1.0", "--top-k", "0", "--min-p", "0.0",
             "--alias", pack, "--chat-template-file", str(serve.TEMPLATE),
             "-c", context, "-np", "23", "--kv-unified", "--cache-ram", cache_ram, "--no-cache-idle-slots",
             "--metrics", "--host", "127.0.0.1", "--port", "8103", "--log-timestamps"]
    if draft is not None:
        argv += ["--checkpoint-every", "32768",
                 "--spec-type", "draft-dspark", "--spec-draft-model", draft,
                 "--spec-draft-n-max", "7", "--spec-draft-n-min", "1",
                 "--spec-draft-p-min", "0", "--spec-draft-sampling", draft_sampling,
                 "--spec-draft-device", "CUDA0,CUDA1,CUDA2,CUDA3", "--spec-draft-ngl", "99",
                 "--spec-draft-ubatch", "256",
                 "--spec-draft-type-k", "q8_0", "--spec-draft-type-v", "q8_0",
                 "--spec-draft-split-mode", "tensor"]
    return argv


def plan(*options):
    return serve.make_plan(serve.arguments(list(options)))


class ProfilePlanTest(unittest.TestCase):
    def test_tensor_4_draft_layout_rides_the_flag(self):
        with tempfile.TemporaryDirectory() as root:
            packs = Path(root)
            draft = packs / serve.DRAFT
            draft.touch()
            plain, _ = plan("--packs", root, "--no-draft")
            self.assertNotIn("--spec-type", plain)
            auto, auto_env = plan("--packs", root)
            self.assertEqual((auto, auto_env), plan("--packs", root, "--draft"))
            for flag, value in {
                "--spec-type": "draft-dspark", "--spec-draft-model": str(draft),
                "--spec-draft-n-max": "7", "--spec-draft-sampling": "probabilistic",
                "--spec-draft-device": "CUDA0,CUDA1,CUDA2,CUDA3", "--spec-draft-type-k": "q8_0",
                "--spec-draft-split-mode": "tensor",
                "--cache-type-k": "q4_0", "--cache-type-k-swa": "q8_0", "-c": "6029312", "-ub": "2048",
                "--spec-draft-ubatch": "256",
            }.items():
                self.assertEqual(auto[auto.index(flag) + 1], value)
            self.assertNotIn("LLAMA_INKLING2_KV_MIXED", auto_env)
            self.assertNotIn("LLAMA_DSPARK_TRIM_BLOCK", auto_env)
            self.assertEqual(plan("--packs", root, "--draft", "--no-dspark-trim-block")[1]["LLAMA_DSPARK_TRIM_BLOCK"], "0")
            greedy, _ = plan("--packs", root, "--draft", "--draft-sampling", "greedy")
            self.assertEqual(greedy[greedy.index("--spec-draft-sampling") + 1], "greedy")
            override, _ = plan("--packs", root, "--draft", "--ubatch-size", "512")
            self.assertEqual(override[override.index("-ub") + 1], "512")
            self.assertEqual(override[override.index("--spec-draft-ubatch") + 1], "256")
            self.assertEqual(plain[plain.index("-ub") + 1], "2048")
            control, _ = plan("--packs", root, "--draft-layout", "--no-draft")
            self.assertEqual(control, auto[:auto.index("--spec-type")])
            custom = ["--packs", root, "--model", str(packs / "custom.gguf")]
            self.assertNotIn("--spec-type", plan(*custom)[0])
            self.assertIn("--spec-type", plan(*custom, "--draft-model", str(draft))[0])
            with self.assertRaises(ValueError):
                plan(*custom, "--draft")
            with self.assertRaises(ValueError):
                plan("--no-draft", "--draft-model", str(draft))

    def test_draft_device_takes_all_a_list_or_one_card(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / serve.DRAFT).touch()
            def draft(*options):
                argv, _ = plan("--packs", root, "--draft", *options)
                return argv, argv[argv.index("--spec-draft-device") + 1], argv[argv.index("-c") + 1]
            default = draft()
            self.assertEqual(default[1:], ("CUDA0,CUDA1,CUDA2,CUDA3", "6029312"))
            self.assertEqual(draft("--draft-device", "all"), default)
            multi = draft("--draft-device", "CUDA3,CUDA1")
            self.assertEqual(multi[1:], ("CUDA3,CUDA1", "6029312"))
            self.assertEqual(multi[0][multi[0].index("--spec-draft-split-mode") + 1], "tensor")
            single = draft("--draft-device", "CUDA3")
            self.assertEqual(single[1:], ("CUDA3", "2097152"))
            self.assertNotIn("--spec-draft-split-mode", single[0])
            self.assertEqual(draft("--draft-device", "CUDA3", "--kv-cache", "f16")[1:], ("CUDA3", "1310720"))
            self.assertEqual(draft("--draft-device", "CUDA3", "--kv-cache", "q4_0")[2], "2097152")
            self.assertEqual(draft("--context", "1048576")[2], "1048576")
            self.assertEqual(draft("--draft-device", "CUDA3", "--context", "2500000")[2], "2500000")

    def test_draft_device_refuses_unknown_repeated_or_empty_names(self):
        for value in ("CUDA4", "CUDA0,CUDA0", "", "CUDA0,", "ALL"):
            with self.subTest(value=value), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                serve.arguments(["--draft-device", value])

    def test_draft_layout_control_takes_the_pool_of_its_draft(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / serve.DRAFT).touch()
            for devices in ((), ("--draft-device", "CUDA3"), ("--draft-device", "CUDA3", "--kv-cache", "f16")):
                with self.subTest(devices=devices):
                    drafted, _ = plan("--packs", root, "--draft", *devices)
                    control, _ = plan("--packs", root, "--draft-layout", "--no-draft", *devices)
                    self.assertEqual(control, drafted[:drafted.index("--spec-type")])

    def test_tensor_4_defaults_to_the_qualified_q3_pack_and_pool(self):
        argv, env = plan()
        self.assertEqual(argv, pinned("Inkling-2-Small-abliterated-e4853745-Q3_K_M-imatrix", "q4_0", "6029312",
                                      cache_ram="262144", projector=str(PACKS / "mmproj-F16.gguf"),
                                      draft=str(PACKS / serve.DRAFT)))
        self.assertEqual(env, TENSOR4_ENV)
        self.assertEqual((argv, env), plan("--profile", "tensor-4"))

    def test_tensor_4_defaults_rely_on_engine_defaults_and_opt_out_explicitly(self):
        argv, env = plan("--profile", "tensor-4")
        self.assertNotIn("GGML_CUDA_FATTN_REL_QUERY_FIRST", env)
        self.assertNotIn("LLAMA_INKLING2_COMPACT_GREEDY", env)
        for key in ENGINE_DEFAULTS:
            self.assertNotIn(key, env)
        self.assertEqual((argv, env), plan())

    def test_tensor_4_can_select_plain_engine_or_bf16_wire(self):
        profile = ("--profile", "tensor-4")
        _, engine = plan(*profile, "--reduction-route", "engine")
        self.assertEqual({key for key in engine if key.startswith("GGML_CUDA")}, set())
        _, q8 = plan(*profile)
        self.assertNotIn("GGML_CUDA_AR_WIRE_Q8", q8)
        self.assertNotIn("GGML_CUDA_AR_GATHER_Q8", q8)
        self.assertNotIn("GGML_CUDA_AR_HOST_OWNER_ROWS", q8)
        _, bf16 = plan(*profile, "--reduction-wire", "bf16")
        self.assertEqual(bf16["GGML_CUDA_AR_WIRE_Q8"], "0")
        self.assertEqual(bf16["GGML_CUDA_AR_GATHER_Q8"], "0")
        with self.assertRaises(ValueError):
            plan(*profile, "--reduction-route", "engine", "--host-owner-rows")

    def test_explicit_tensor_4_overrides(self):
        argv, env = plan("--profile", "tensor-4", "--no-draft", "--reduction-wire", "bf16",
                         "--no-host-owner-rows", "--no-prefix-copy", "--no-mean-mask-decode", "--no-bucket-prefill-kv", "--no-stable-prefill", "--no-sort-expert-rows",
                         "--no-query-first-decode", "--no-compact-greedy",
                         "--no-kv-runs", "--no-packed-prefill", "--no-f32-few", "--no-moe-fuse", "--no-mmq-tma",
                         "--no-l2-persist", "--no-l2-expert-warm", "--no-router-bake", "--no-moe-route-gate", "--no-ar-copy-capture",
                         "--no-keep-prompt-graphs", "--prompt-shapes", "0",
                         "--kv-cache", "f16", "--no-kv-mixed", "--swa-kv-cache", "f16",
                         "--keep-graphs", "0", "--checkpoint-rows", "0", "--checkpoint-ram", "0", "--no-prompt-shapes",
                         "--cache-ram", "0", "--context", "1048576", "--slots", "8", "--slot-context", "131072",
                         "--expert-row-limit", "auto", "--expert-layout", "auto", "--checkpoint-every", "0")
        for flag, expected in [("--cache-ram", "0"), ("-c", "1048576"), ("-np", "8"), ("--checkpoint-every", "0")]:
            self.assertEqual(argv[argv.index(flag)+1], expected)
        self.assertEqual(env, {**HOST_ROUTE, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1,2,3",
                               "LLAMA_KV_SEQ_CELLS": "131072",
                               "LD_LIBRARY_PATH": str(serve.ROOT / "build/bin"),
                               "LLAMA_SLOT_PREFIX_COPY": "0",
                               "LLAMA_GRAPH_SLOTS": "3", "GGML_META_CAPTURE_GRAPHS": "4",
                               "LLAMA_RS_FIXED_ROWS": "0", "LLAMA_GRAPH_ANY_SEQS": "0",
                               "LLAMA_GRAPH_PROMPT_KEPT": "0", "LLAMA_RS_STAGE_ROWS": "0",
                               "LLAMA_INKLING2_BUCKET_PREFILL_KV": "0", "GGML_CUDA_MMVQ_EXPERT_SORT_23": "0",
                               "LLAMA_INKLING2_MEAN_MASK_DECODE": "0", "GGML_CUDA_FATTN_REL_QUERY_FIRST": "0",
                               "LLAMA_INKLING2_COMPACT_GREEDY": "0", "LLAMA_INKLING2_KV_RUNS": "0",
                               "GGML_CUDA_FATTN_REL_RUNS_SHARED": "0", "GGML_CUDA_FATTN_REL_PACKED_PREFILL": "0",
                               "GGML_CUDA_F32_FEW": "0", "GGML_CUDA_MOE_FUSE": "0", "GGML_CUDA_MMQ_TMA": "0",
                               "GGML_CUDA_INKLING2_L2_PERSIST": "0", "GGML_CUDA_L2_EXPERT_WARM": "0",
                               "LLAMA_INKLING2_ROUTER_BAKE": "0", "GGML_CUDA_MOE_ROUTE_GATE": "0",
                               "GGML_CUDA_AR_COPY_ENGINE_CAPTURE": "0",
                               "LLAMA_PROMPT_SHAPES": "0", "LLAMA_INKLING2_EXPERT_LAYOUT": "auto",
                               "GGML_CUDA_AR_WIRE_Q8": "0", "GGML_CUDA_AR_GATHER_Q8": "0"})

    def test_every_pool_holds_a_full_session_and_fits_the_combined_session_limits(self):
        for name in serve.PROFILES:
            argv, env = plan("--profile", name)
            context = int(argv[argv.index("-c") + 1])
            slot_context = int(env["LLAMA_KV_SEQ_CELLS"])
            self.assertLessEqual(slot_context, context, name)
            self.assertLessEqual(context, serve.SLOTS * slot_context, name)

    def test_no_profile_carries_glm_only_settings_or_a_stock_pack(self):
        for name in serve.PROFILES:
            argv, env = plan("--profile", name)
            with self.subTest(profile=name):
                text = " ".join(argv).lower()
                for glm in ("-ctki", "glm", "unsloth", "ud-"):
                    self.assertNotIn(glm, text)
                for key in ("LLAMA_INDEXER_Q8_QUERY", "LLAMA_MTP_DEVICE_H", "LLAMA_SPEC_COUPLED"):
                    self.assertNotIn(key, env)


class OptionTest(unittest.TestCase):
    def test_idle_offload_is_opt_in(self):
        self.assertNotIn("--slot-idle-offload", plan()[0])
        for seconds in ("0", "900"):
            argv, _ = plan("--slot-idle-offload", seconds)
            self.assertEqual(argv[argv.index("--slot-idle-offload") + 1], seconds)
        with self.assertRaisesRegex(ValueError, "slot-idle-offload"):
            plan("--slot-idle-offload", "-1")

    def test_prefix_cache_pins_is_opt_in(self):
        self.assertNotIn("--prefix-cache-pins", plan()[0])
        for limit in ("0", "4"):
            argv, _ = plan("--prefix-cache-pins", limit)
            self.assertEqual(argv[argv.index("--prefix-cache-pins") + 1], limit)
        with self.assertRaisesRegex(ValueError, "prefix-cache-pins"):
            plan("--prefix-cache-pins", "-1")

    def test_cross_session_prefix_copy_can_be_disabled(self):
        self.assertEqual(plan("--prefix-copy")[1], TENSOR4_ENV)
        self.assertEqual(plan("--no-prefix-copy")[1]["LLAMA_SLOT_PREFIX_COPY"], "0")

    def test_prefill_kv_buckets_can_be_disabled(self):
        key = "LLAMA_INKLING2_BUCKET_PREFILL_KV"
        self.assertEqual(plan("--no-bucket-prefill-kv")[1][key], "0")
        self.assertNotIn(key, plan("--bucket-prefill-kv")[1])
        self.assertEqual(plan("--stable-prefill")[1]["GGML_CUDA_FATTN_REL_PREFILL_F32"], "1")
        self.assertNotIn("GGML_CUDA_FATTN_REL_PREFILL_F32", plan("--no-stable-prefill")[1])
        self.assertNotIn("GGML_CUDA_MMVQ_EXPERT_SORT_23", plan("--sort-expert-rows")[1])
        self.assertEqual(plan("--no-sort-expert-rows")[1]["GGML_CUDA_MMVQ_EXPERT_SORT_23"], "0")

    def test_decode_changes_switch_on_and_off_one_by_one(self):
        query_first, compact = "GGML_CUDA_FATTN_REL_QUERY_FIRST", "LLAMA_INKLING2_COMPACT_GREEDY"
        self.assertEqual(plan("--no-query-first-decode")[1][query_first], "0")
        self.assertEqual(plan("--no-compact-greedy")[1][compact], "0")
        both = plan("--no-query-first-decode", "--no-compact-greedy")[1]
        self.assertEqual(both[query_first], "0")
        self.assertEqual(both[compact], "0")

    def test_mean_mask_decode_can_be_disabled(self):
        key = "LLAMA_INKLING2_MEAN_MASK_DECODE"
        self.assertEqual(plan("--no-mean-mask-decode")[1][key], "0")
        self.assertNotIn(key, plan("--mean-mask-decode")[1])

    def test_packs_folder_model_and_projector_overrides(self):
        argv, _ = plan("--packs", "/data/packs")
        self.assertEqual(argv[1:5], ["-m", "/data/packs/Inkling-2-Small-abliterated-e4853745-Q3_K_M-imatrix.gguf",
                                     "--mmproj", "/data/packs/mmproj-F16.gguf"])
        argv, _ = plan("--model", "/m/first.gguf", "--mmproj", "/m/proj.gguf")
        self.assertEqual(argv[1:5], ["-m", "/m/first.gguf", "--mmproj", "/m/proj.gguf"])
        argv, _ = plan("--text-only")
        self.assertNotIn("--mmproj", argv)
        with self.assertRaises(ValueError):
            plan("--text-only", "--mmproj", "/m/proj.gguf")

    def test_sessions_pool_and_cache_type_take_their_options(self):
        argv, env = plan("--slots", "8", "--context", "4194304", "--slot-context", "524288", "--kv-cache", "q8_0")
        self.assertEqual(argv[argv.index("-np") + 1], "8")
        self.assertEqual(argv[argv.index("-c") + 1], "4194304")
        self.assertEqual(argv[argv.index("--cache-type-k") + 1], "q8_0")
        self.assertEqual(argv[argv.index("--cache-type-v") + 1], "q8_0")
        self.assertEqual(env["LLAMA_KV_SEQ_CELLS"], "524288")
        for options in (["--slots", "0"], ["--slots", "257"], ["--context", "262144"], ["--slot-context", "128"],
                        ["--port", "0"], ["--prompt-step", "-1"], ["--prompt-step-ms", "0"], ["--cache-ram", "-2"],
                        ["--host", "a\nb"], ["--ubatch-size", "0"], ["--ubatch-size", "2049"]):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan(*options)

    def test_prompt_step_controls(self):
        argv, _ = plan("--prompt-step", "256", "--prompt-step-ms", "40", "--ubatch-size", "512")
        self.assertEqual(argv[argv.index("-ub") + 1], "512")
        self.assertEqual(argv[argv.index("-b") + 1], "2048")
        self.assertEqual(argv[argv.index("--prompt-step") + 1], "256")
        self.assertEqual(argv[argv.index("--prompt-step-ms") + 1], "40")
        self.assertEqual(argv[argv.index("--prompt-chunk") + 1], "128")
        self.assertNotIn("--prompt-step-ms", plan()[0])

    def test_tensor_4_prompt_step_matches_the_prompt_shape(self):
        # beside decode, prompt rows match the 256-row retained prompt shape; the command line still wins
        argv, _ = plan()
        self.assertEqual(argv[argv.index("--prompt-step") + 1], "256")
        self.assertEqual(argv[argv.index("-b") + 1], "2048")
        for step in ("1024", "0"):
            with self.subTest(step=step):
                argv, _ = plan("--prompt-step", step)
                self.assertEqual(argv[argv.index("--prompt-step") + 1], step)

    def test_q3_pack_can_keep_sliding_kv_at_f16(self):
        argv, _ = plan("--kv-cache", "q8_0", "--swa-kv-cache", "f16")
        self.assertEqual(argv[argv.index("-m") + 1], plan()[0][2])
        for side in ("k", "v"):
            self.assertEqual(argv[argv.index("--cache-type-" + side) + 1], "q8_0")
            self.assertEqual(argv[argv.index("--cache-type-" + side + "-swa") + 1], "f16")

    def test_packed_mask_can_be_disabled(self):
        self.assertIn("--attn-mask-bits", plan()[0])
        self.assertNotIn("--attn-mask-bits", plan("--no-attn-mask-bits")[0])
        self.assertIn("--attn-mask-bits", plan("--attn-mask-bits")[0])

    def test_reference_sinks_keep_packed_attention(self):
        argv, env = plan("--reference-sinks")
        self.assertEqual(argv, plan()[0])
        self.assertEqual(env, {**TENSOR4_ENV, "LLAMA_INKLING2_SHIFT_SINKS": "1"})

    def test_graph_retention(self):
        env = plan()[1]
        self.assertNotIn("LLAMA_GRAPH_SLOTS", env)
        self.assertNotIn("GGML_META_CAPTURE_GRAPHS", env)
        env = plan("--checkpoint-rows", "0")[1]
        self.assertEqual((env["LLAMA_GRAPH_SLOTS"], env["GGML_META_CAPTURE_GRAPHS"]), ("64", "76"))

    def test_saved_graph_counts_win_over_the_profile(self):
        with tempfile.TemporaryDirectory() as root:
            out, tuned = Path(root), Path(root) / "tuned.json"
            (out / "best.json").write_text(json.dumps({"settings": {"LLAMA_GRAPH_SLOTS": "48", "GGML_META_CAPTURE_GRAPHS": "62"},
                                                       "tokens_per_second": 100, "baseline_tokens_per_second": 99}))
            subprocess.run([sys.executable, str(serve.ROOT / "scripts/inkling2/search.py"), "apply", "--out", root,
                            "--tuned", str(tuned)], check=True, stdout=subprocess.DEVNULL)
            env = plan("--tuned", str(tuned))[1]
            self.assertEqual((env["LLAMA_GRAPH_SLOTS"], env["GGML_META_CAPTURE_GRAPHS"]), ("48", "62"))
            cli = plan("--tuned", str(tuned), "--keep-graphs", "32")[1]
            self.assertEqual(cli["LLAMA_GRAPH_SLOTS"], "32")
            self.assertEqual(cli["GGML_META_CAPTURE_GRAPHS"], "46")
            tuned.write_text(json.dumps({"tensor-4": {"LLAMA_GRAPH_SLOTS": "48"}}))
            self.assertEqual(plan("--tuned", str(tuned))[1]["GGML_META_CAPTURE_GRAPHS"], "62")
            tuned.write_text(json.dumps({"tensor-4": {"--keep-graphs": "40", "--ubatch-size": "512"}}))
            argv, env = plan("--tuned", str(tuned))
            self.assertEqual((env["LLAMA_GRAPH_SLOTS"], env["GGML_META_CAPTURE_GRAPHS"]), ("40", "54"))
            self.assertEqual(argv[argv.index("-ub") + 1], "512")
            cli_argv = plan("--tuned", str(tuned), "-ub", "1024")[0]
            self.assertEqual(cli_argv[cli_argv.index("-ub") + 1], "1024")
            tuned.write_text("{}")
            env = plan("--tuned", str(tuned))[1]
            self.assertEqual((env.get("LLAMA_GRAPH_SLOTS"), env.get("GGML_META_CAPTURE_GRAPHS")), (None, None))

    def test_saved_graph_counts_resolve_once(self):
        def counts(env):
            return env.get("LLAMA_GRAPH_SLOTS"), env.get("GGML_META_CAPTURE_GRAPHS")
        with tempfile.TemporaryDirectory() as root:
            out, tuned = Path(root), Path(root) / "tuned.json"
            def apply(settings):
                (out / "best.json").write_text(json.dumps({"settings": settings, "tokens_per_second": 100,
                                                           "baseline_tokens_per_second": 99}))
                subprocess.run([sys.executable, str(serve.ROOT / "scripts/inkling2/search.py"), "apply", "--out", root,
                                "--tuned", str(tuned)], check=True, stdout=subprocess.DEVNULL)
            apply({"LLAMA_GRAPH_SLOTS": "48", "GGML_META_CAPTURE_GRAPHS": "62"})
            apply({"--keep-graphs": "32"})
            self.assertEqual(counts(plan("--tuned", str(tuned))[1]), ("32", "46"))
            tuned.write_text(json.dumps({"tensor-4": {"--keep-graphs": "40", "LLAMA_GRAPH_SLOTS": "48"}}))
            self.assertEqual(counts(plan("--tuned", str(tuned))[1]), ("40", "54"))
            tuned.write_text(json.dumps({"tensor-4": {"LLAMA_GRAPH_SLOTS": "0", "GGML_META_CAPTURE_GRAPHS": "62"}}))
            off = plan("--tuned", str(tuned))[1]
            self.assertEqual(off, plan("--keep-graphs", "0")[1])
            self.assertEqual((counts(off), off["LLAMA_GRAPH_ANY_SEQS"]), (("3", "4"), "0"))
            # a bad saved count leaves the profile's 64 and 78, the engine's own
            for bad in ("-1", "x"):
                tuned.write_text(json.dumps({"tensor-4": {"LLAMA_GRAPH_SLOTS": bad}}))
                with mock.patch("sys.stderr"):
                    self.assertEqual(counts(plan("--tuned", str(tuned))[1]), (None, None))
            for bad in (-0.5, "-0.5", 2.0, True):
                tuned.write_text(json.dumps({"tensor-4": {"LLAMA_GRAPH_SLOTS": bad}}))
                with mock.patch("sys.stderr"):
                    self.assertEqual(counts(plan("--tuned", str(tuned))[1]), (None, None))
            tuned.write_text(json.dumps({"tensor-4": {"LLAMA_GRAPH_SLOTS": 1024}}))
            self.assertEqual(counts(plan("--tuned", str(tuned))[1]), ("1024", "1024"))
            tuned.write_text(json.dumps({"tensor-4": {"LLAMA_GRAPH_SLOTS": "1000", "GGML_META_CAPTURE_GRAPHS": "2000"}}))
            self.assertEqual(counts(plan("--tuned", str(tuned))[1]), ("1000", "1024"))
            tuned.write_text(json.dumps({"tensor-4": {"LLAMA_GRAPH_SLOTS": "257"}}))
            self.assertEqual(counts(plan("--tuned", str(tuned))[1]), ("257", "271"))
            self.assertEqual(counts(plan("--tuned", str(tuned), "--keep-graphs", "16")[1]), ("16", "30"))
        env = plan("--keep-graphs", "32")[1]
        self.assertEqual(env, plan("--kept-graphs", "32")[1])
        self.assertEqual(env["LLAMA_GRAPH_SLOTS"], "32")
        self.assertEqual(env["GGML_META_CAPTURE_GRAPHS"], "46")
        self.assertNotIn("LLAMA_GRAPH_PROMPT_KEPT", env)
        no_pk = plan("--keep-graphs", "32", "--no-keep-prompt-graphs")[1]
        self.assertEqual(no_pk["GGML_META_CAPTURE_GRAPHS"], "38")
        self.assertEqual(no_pk["LLAMA_GRAPH_PROMPT_KEPT"], "0")
        self.assertEqual(plan("--keep-graphs", "16")[1]["LLAMA_GRAPH_SLOTS"], "16")
        self.assertEqual(plan("--keep-graphs", "0")[1]["LLAMA_GRAPH_SLOTS"], "3")
        self.assertEqual(plan("--keep-graphs", "0")[1]["LLAMA_RS_FIXED_ROWS"], "0")
        self.assertEqual(plan("--keep-graphs", "0")[1]["LLAMA_GRAPH_ANY_SEQS"], "0")
        for count in ("-1", "257"):
            with self.assertRaises(ValueError):
                plan("--keep-graphs", count)

    def test_prompt_shapes_and_quantized_kv_knobs(self):
        env = plan("--prompt-shapes", "8", "--prompt-shape-rows", "256")[1]
        self.assertNotIn("LLAMA_PROMPT_SHAPES", env)
        self.assertEqual(env["LLAMA_PROMPT_SHAPE_SMALL"], "8")
        self.assertEqual(env["LLAMA_PROMPT_SHAPE_ROWS"], "256")
        self.assertEqual(plan("--prompt-shape-rows", "512")[1]["LLAMA_PROMPT_SHAPE_ROWS"], "512")
        with self.assertRaises(ValueError):
            plan("--prompt-shapes", "0", "--prompt-shape-rows", "256")
        with self.assertRaises(ValueError):
            plan("--no-prompt-shapes", "--prompt-shape-rows", "256")
        self.assertNotIn("GGML_CUDA_FATTN_REL_DECODE_ONE_BYTE", plan("--kv-cache", "q8_0")[1])
        self.assertNotIn("GGML_CUDA_FATTN_REL_DECODE_Q4", plan("--kv-cache", "q4_0")[1])

    def test_one_byte_and_mixed_kv(self):
        argv, env = plan("--kv-cache", "f8_e4m3", "--no-kv-mixed", "--swa-kv-cache", "f16")
        self.assertEqual(argv[argv.index("--cache-type-k") + 1], "f8_e4m3")
        self.assertEqual(argv[argv.index("--cache-type-v") + 1], "f8_e4m3")
        self.assertEqual(env["LLAMA_INKLING2_KV_MIXED"], "0")
        self.assertNotIn("LLAMA_INKLING2_KV_MIXED", plan()[1])
        f16_argv, f16_env = plan("--kv-cache", "f16", "--swa-kv-cache", "f16")
        self.assertNotIn("LLAMA_INKLING2_KV_MIXED", f16_env)
        self.assertEqual(f16_argv[f16_argv.index("-c") + 1], "2752512")
        self.assertEqual(plan("--kv-cache", "f16", "--no-keep-prompt-graphs")[0][f16_argv.index("-c") + 1], "3014656")
        for cold in ("q8_0", "f8_e4m3"):
            env = plan("--kv-cache", cold, "--kv-mixed", "--swa-kv-cache", "f16")[1]
            self.assertNotIn("LLAMA_INKLING2_KV_MIXED", env)
            self.assertNotIn("LLAMA_INKLING2_KV_MIXED_HOT", env)
        env = plan("--kv-cache", "q4_0", "--kv-mixed", "--kv-mixed-hot", "2048")[1]
        self.assertEqual(env["LLAMA_INKLING2_KV_MIXED_HOT"], "2048")
        for bad in (["--kv-cache", "f16", "--kv-mixed"], ["--kv-cache", "q8_0", "--no-kv-mixed", "--kv-mixed-hot", "2048"],
                    ["--kv-cache", "q8_0", "--kv-mixed", "--kv-mixed-hot", "32"]):
            with self.assertRaises(ValueError):
                plan(*bad)

    def test_prompt_shapes_default_on_and_both_overrides(self):
        default = plan()[1]
        self.assertNotIn("LLAMA_PROMPT_SHAPES", default)
        self.assertNotIn("LLAMA_PROMPT_SHAPE_SMALL", default)
        self.assertNotIn("LLAMA_PROMPT_SHAPE_ROWS", default)
        self.assertEqual(plan("--prompt-shapes", "32")[1], default)
        self.assertEqual(plan("--prompt-shapes", "8")[1]["LLAMA_PROMPT_SHAPE_SMALL"], "8")
        self.assertEqual(plan("--prompt-shapes", "4")[1]["LLAMA_PROMPT_SHAPE_SMALL"], "4")
        off = plan("--no-prompt-shapes")[1]
        self.assertEqual(off["LLAMA_PROMPT_SHAPES"], "0")
        for key in ("LLAMA_PROMPT_SHAPE_SMALL", "LLAMA_PROMPT_SHAPE_ROWS"):
            self.assertNotIn(key, off)
        self.assertEqual(off, {**{k: v for k, v in default.items() if not k.startswith("LLAMA_PROMPT_SHAPE")}, "LLAMA_PROMPT_SHAPES": "0"})
        # the last of the two on the command line wins
        self.assertEqual(plan("--no-prompt-shapes", "--prompt-shapes", "16")[1]["LLAMA_PROMPT_SHAPE_SMALL"], "16")
        self.assertEqual(plan("--prompt-shapes", "16", "--no-prompt-shapes")[1]["LLAMA_PROMPT_SHAPES"], "0")
        with tempfile.TemporaryDirectory() as root:
            tuned = Path(root) / "tuned.json"
            tuned.write_text(json.dumps({"tensor-4": {"--prompt-shapes": "8"}}))
            self.assertEqual(plan("--tuned", str(tuned))[1]["LLAMA_PROMPT_SHAPE_SMALL"], "8")
            self.assertEqual(plan("--tuned", str(tuned), "--no-prompt-shapes")[1]["LLAMA_PROMPT_SHAPES"], "0")
            tuned.write_text(json.dumps({"tensor-4": {"--prompt-shapes": "off"}}))
            self.assertEqual(plan("--tuned", str(tuned))[1]["LLAMA_PROMPT_SHAPES"], "0")
            self.assertEqual(plan("--tuned", str(tuned), "--prompt-shapes", "32")[1], default)

    def test_expert_row_limit_only_overrides_sm120_kquants(self):
        self.assertEqual(plan("--expert-row-limit", "23")[1], TENSOR4_ENV)
        for count in ("8", "32"):
            env = plan("--expert-row-limit", count)[1]
            self.assertEqual(env, {**TENSOR4_ENV, "GGML_CUDA_MMVQ_KQUANT_MMID_MAX": count})
        argv, env = plan("--profile", "tensor-4", "--expert-row-limit", "16", "--checkpoint-every", "8192")
        self.assertEqual(env["GGML_CUDA_MMVQ_KQUANT_MMID_MAX"], "16")
        self.assertEqual(argv[argv.index("--checkpoint-every") + 1], "8192")
        for count in ("7", "33"):
            with self.assertRaises(ValueError):
                plan("--expert-row-limit", count)

    def test_expert_layout_and_ledger_options(self):
        self.assertEqual(plan()[1]["LLAMA_INKLING2_EXPERT_LAYOUT"], "rotated")
        self.assertEqual(plan("--expert-layout", "contiguous")[1]["LLAMA_INKLING2_EXPERT_LAYOUT"], "contiguous")
        self.assertEqual(plan("--expert-layout", "auto")[1]["LLAMA_INKLING2_EXPERT_LAYOUT"], "auto")
        self.assertNotIn("GGML_LEDGER", plan()[1])
        self.assertEqual(plan("--ledger")[1]["GGML_LEDGER"], "1")
        self.assertNotIn("GGML_LEDGER_FILE", plan("--ledger")[1])
        lf_env = plan("--ledger-file", "/tmp/inkling-ledger.json")[1]
        self.assertEqual(lf_env["GGML_LEDGER"], "1")
        self.assertEqual(lf_env["GGML_LEDGER_FILE"], "/tmp/inkling-ledger.json")

    def test_slot_exchange_controls(self):
        argv, env = plan("--cache-ram", "262144", "--save-async", "--restore-async", "--ctx-checkpoints", "8", "--checkpoint-every", "8192")
        self.assertEqual(argv[argv.index("--cache-ram") + 1], "262144")
        self.assertEqual(argv[argv.index("--ctx-checkpoints") + 1], "8")
        self.assertEqual(argv[argv.index("--checkpoint-every") + 1], "8192")
        with self.assertRaises(ValueError):
            plan("--ctx-checkpoints", "-1")
        with self.assertRaises(ValueError):
            plan("--checkpoint-every", "-1")
        self.assertIn("--no-cache-idle-slots", argv)
        self.assertEqual(env, TENSOR4_ENV)
        self.assertEqual(plan("--save-sync")[1]["LLAMA_STATE_SAVE_ASYNC"], "0")
        self.assertNotIn("LLAMA_STATE_RESTORE_ASYNC", plan("--save-sync")[1])
        self.assertEqual(plan("--restore-sync")[1]["LLAMA_STATE_RESTORE_ASYNC"], "0")
        self.assertNotIn("LLAMA_STATE_SAVE_ASYNC", plan("--restore-sync")[1])
        for key in ("LLAMA_STATE_SAVE_ASYNC", "LLAMA_STATE_RESTORE_ASYNC"):
            self.assertNotIn(key, plan("--cache-ram", "0")[1])

    def test_reduction_wire_and_route(self):
        env = plan()[1]
        self.assertNotIn("GGML_CUDA_AR_WIRE_Q8", env)
        self.assertNotIn("GGML_CUDA_AR_GATHER_Q8", env)
        self.assertEqual(plan("--reduction-route", "host")[1], TENSOR4_ENV)
        self.assertEqual(plan("--reduction-route", "host-sliced")[1], {**TENSOR4_ENV, "GGML_CUDA_AR_GATHER_HOST_SLICES": "1"})
        env = plan("--reduction-route", "engine")[1]
        for key in HOST_ROUTE:
            self.assertNotIn(key, env)
        nccl_env = plan("--reduction-route", "engine", "--nccl-sliced-gather")[1]
        self.assertEqual(nccl_env, {**env, "GGML_CUDA_NCCL_GATHER_SLICES": "1", "LLAMA_INKLING2_GATHER_TRANSPOSE": "1"})
        bf16_env = plan("--reduction-wire", "bf16")[1]
        self.assertEqual(plan("--reduction-wire", "bf16", "--host-owner-rows")[1],
                         {**bf16_env, "GGML_CUDA_AR_HOST_OWNER_ROWS": "1"})
        self.assertEqual(plan("--reduction-route", "engine", "--no-ar-copy-capture")[1]["GGML_CUDA_AR_COPY_ENGINE_CAPTURE"], "0")
        with tempfile.TemporaryDirectory() as root:
            tuned = Path(root) / "tuned.json"
            tuned.write_text(json.dumps({"tensor-4": {
                "GGML_CUDA_AR_WIRE_Q8": "1", "GGML_CUDA_AR_GATHER_Q8": "1",
                "GGML_CUDA_F32_FEW": "0", "LLAMA_INKLING2_KV_MIXED": "0",
                "LLAMA_STATE_SAVE_ASYNC": "0", "LLAMA_STATE_RESTORE_ASYNC": "0",
                "LLAMA_PROMPT_SHAPES": "1", "LLAMA_PROMPT_SHAPE_SMALL": "16",
                "LLAMA_PROMPT_SHAPE_ROWS": "128", "LLAMA_CHECKPOINT_RAM_MIB": "4096",
            }}))
            # saved tuning stands when no explicit CLI override is given
            kept = plan("--tuned", str(tuned))[1]
            self.assertEqual(kept["GGML_CUDA_F32_FEW"], "0")
            self.assertEqual(kept["LLAMA_INKLING2_KV_MIXED"], "0")
            self.assertEqual(kept["LLAMA_STATE_SAVE_ASYNC"], "0")
            self.assertEqual(kept["LLAMA_STATE_RESTORE_ASYNC"], "0")
            self.assertNotIn("LLAMA_PROMPT_SHAPES", kept)
            self.assertNotIn("GGML_CUDA_AR_WIRE_Q8", kept)
            self.assertEqual(kept["LLAMA_CHECKPOINT_RAM_MIB"], "16384")
            # explicit CLI flags override saved tuning
            cleared = plan("--tuned", str(tuned), "--reduction-wire", "bf16", "--host-owner-rows",
                           "--f32-few", "--kv-mixed", "--save-async", "--restore-async",
                           "--no-prompt-shapes", "--checkpoint-ram", "0")[1]
            self.assertEqual(cleared["GGML_CUDA_AR_WIRE_Q8"], "0")
            self.assertEqual(cleared["GGML_CUDA_AR_GATHER_Q8"], "0")
            self.assertNotIn("GGML_CUDA_F32_FEW", cleared)
            self.assertNotIn("LLAMA_INKLING2_KV_MIXED", cleared)
            self.assertNotIn("LLAMA_STATE_SAVE_ASYNC", cleared)
            self.assertNotIn("LLAMA_STATE_RESTORE_ASYNC", cleared)
            self.assertEqual(cleared["LLAMA_PROMPT_SHAPES"], "0")
            self.assertNotIn("LLAMA_PROMPT_SHAPE_SMALL", cleared)
            self.assertNotIn("LLAMA_PROMPT_SHAPE_ROWS", cleared)
            self.assertNotIn("LLAMA_CHECKPOINT_RAM_MIB", cleared)
            self.assertEqual(cleared["GGML_CUDA_AR_HOST_OWNER_ROWS"], "1")
        for incompatible in (("--nccl-sliced-gather",), ("--host-owner-rows", "--reduction-route", "engine"),
                             ("--host-owner-rows", "--reduction-wire", "q8"), ("--host-owner-rows",)):
            with self.assertRaises(ValueError):
                plan(*incompatible)


class DryRunTest(unittest.TestCase):
    def dry_run(self, *options, env=None):
        run = subprocess.run([sys.executable, str(Path(serve.__file__)), "--dry-run", *options],
                             capture_output=True, text=True, env=env, check=True)
        return json.loads(run.stdout)

    def test_dry_run_prints_the_pinned_plan_and_starts_nothing(self):
        clean = {"PATH": os.environ.get("PATH", "")}
        out = self.dry_run(env=clean)
        self.assertEqual(out, {"argv": plan()[0], "env": TENSOR4_ENV, "removed": []})
        self.assertEqual(out, self.dry_run(env=clean))

    def test_dry_run_keeps_its_contract_with_a_draft_device_list(self):
        clean = {"PATH": os.environ.get("PATH", "")}
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / serve.DRAFT).touch()
            options = ["--packs", root, "--draft", "--draft-device", "all", "--tuned", os.devnull]
            out = self.dry_run(*options, env=clean)
        self.assertEqual(set(out), {"argv", "env", "removed"})
        self.assertEqual(out["argv"][out["argv"].index("--spec-draft-device") + 1], "CUDA0,CUDA1,CUDA2,CUDA3")
        self.assertEqual(out["argv"][out["argv"].index("-c") + 1], "6029312")

    def test_qualifier_dry_run_uses_tensor_4_and_honors_opt_outs(self):
        options = ["--profile", "tensor-4", "--no-prefix-copy", "--no-mean-mask-decode", "--no-host-owner-rows", "--no-bucket-prefill-kv", "--stable-prefill",
                   "--expert-row-limit", "auto", "--checkpoint-every", "0"]
        run = subprocess.run([sys.executable, str(Path(serve.__file__).with_name("qualify.py")), "--dry-run", "--out", "/unused",
                              "--routes", "host-sliced", "engine", *options], capture_output=True, text=True, check=True)
        for route, launch in json.loads(run.stdout)["routes"].items():
            argv, env = plan(*options, "--reduction-route", route, "--log-verbosity", "4")
            self.assertEqual((launch["argv"], launch["settings"]), (argv, env))

    def test_dry_run_reports_and_exec_removes_inherited_engine_overrides(self):
        inherited = {"PATH": os.environ.get("PATH", ""), "GGML_CUDA_AR_HOST_OWNER_ROWS": "1", "LLAMA_SPEC_COUPLED": "1",
                     "LLAMA_API_KEY": "k"}
        out = self.dry_run(env=inherited)
        self.assertEqual(out["removed"], ["GGML_CUDA_AR_HOST_OWNER_ROWS", "LLAMA_SPEC_COUPLED"])
        env = serve.execution_environment(plan()[1], inherited)
        self.assertNotIn("GGML_CUDA_AR_HOST_OWNER_ROWS", env)
        self.assertNotIn("LLAMA_SPEC_COUPLED", env)
        self.assertEqual(env["LLAMA_API_KEY"], "k")

    def test_a_changed_template_is_refused(self):
        with mock.patch.object(serve, "TEMPLATE_SHA256", "0" * 64), self.assertRaises(ValueError):
            serve.main(serve.arguments(["--dry-run"]))

    def test_a_launch_without_its_pack_is_refused_before_exec(self):
        args = serve.arguments(["--packs", "/nonexistent/packs", "--server", sys.executable])
        with mock.patch.object(os, "execve") as execve, self.assertRaisesRegex(ValueError, "missing local model"):
            serve.main(args)
        execve.assert_not_called()

    def test_draft_adaptive_option(self):
        self.assertNotIn("--spec-draft-dspark-adaptive", plan()[0])
        self.assertIn("--spec-draft-dspark-adaptive", plan("--draft-adaptive")[0])
        self.assertNotIn("--spec-draft-dspark-adaptive", plan("--draft-adaptive", "--no-draft-adaptive")[0])
        with self.assertRaisesRegex(ValueError, "draft-adaptive requires a draft"):
            plan("--no-draft", "--draft-adaptive")
        with self.assertRaisesRegex(ValueError, "draft-adaptive requires a draft"):
            plan("--model", "/tmp/custom.gguf", "--draft-adaptive")


if __name__ == "__main__":
    unittest.main()
