"""Unit tests for real-world non-greedy, multi-session, long-context Inkling 2 benchmarks."""
import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cc_turns_bench
import churn
import long_ctx_bench
import mixed_prefill
import qualify
import search
import serve


class MockServer:
    """Tiny local HTTP server recording requests and emitting SSE/JSON responses."""

    def __init__(self, handler_fn):
        self.requests = []
        self.lock = threading.Lock()
        self.handler_fn = handler_fn

        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *_):
                pass

            def do_GET(self):
                with outer.lock:
                    outer.requests.append(("GET", self.path, None))
                outer.handler_fn(self, "GET", self.path, None)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length)) if length else {}
                with outer.lock:
                    outer.requests.append(("POST", self.path, body))
                outer.handler_fn(self, "POST", self.path, body)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.httpd.shutdown()
        self.httpd.server_close()


def send_json(handler, payload, status=200):
    raw = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def send_text(handler, text, status=200):
    raw = text.encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "text/plain")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


class QualifyRealWorldTest(unittest.TestCase):
    def test_cli_defaults_and_overrides(self):
        args = qualify.parse_args(["--out", "/tmp/q-out"])
        self.assertEqual(args.temperature, 1.0)
        self.assertEqual(args.top_p, 1.0)
        self.assertEqual(args.top_k, 0)
        self.assertEqual(args.min_p, 0.0)
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.sessions, qualify.SLOTS)
        self.assertEqual(args.reader_tokens, qualify.READER)
        self.assertEqual(args.peer_prompt, 128)
        self.assertIsNone(args.draft_sampling)

        custom = qualify.parse_args([
            "--out", "/tmp/q-out",
            "--temperature", "0",
            "--top-p", "0.95",
            "--top-k", "40",
            "--min-p", "0.05",
            "--seed", "99",
            "--sessions", "8",
            "--reader-tokens", "65536",
            "--peer-prompt", "65536",
            "--draft-sampling", "probabilistic",
        ])
        self.assertEqual(custom.temperature, 0.0)
        self.assertEqual(custom.sessions, 8)
        self.assertEqual(custom.reader_tokens, 65536)
        self.assertEqual(custom.peer_prompt, 65536)
        self.assertEqual(custom.draft_sampling, "probabilistic")

    def test_launch_plan_forwards_draft_sampling(self):
        args = qualify.parse_args(["--out", "/tmp/q-out", "--draft-sampling", "probabilistic"])
        plan = qualify.launch_plan(args, "host")
        self.assertIn("--draft-sampling", plan["command"])
        self.assertEqual(plan["argv"][plan["argv"].index("--spec-draft-sampling") + 1], "probabilistic")

    def test_balanced_non_greedy_and_single_session(self):
        def handle(handler, method, path, body):
            if path == "/tokenize":
                send_json(handler, {"tokens": list(range(1, 200))})
                return
            if path == "/completion":
                handler.send_response(200)
                handler.end_headers()
                n_pred = body["n_predict"]
                for i in range(n_pred):
                    time.sleep(0.002)
                    ev = {"content": "a", "tokens": [100 + i], "stop": False}
                    handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                    handler.wfile.flush()
                done = {"content": "", "tokens": [], "stop": True, "truncated": False,
                        "timings": {"prompt_n": len(body["prompt"]), "cache_n": 0, "predicted_n": n_pred}}
                handler.wfile.write(b"data: " + json.dumps(done).encode() + b"\n\n")

        with MockServer(handle) as srv, tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                port=srv.httpd.server_port, sessions=1, balanced_tokens=4, timeout=10,
                temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, seed=42,
            )
            res = qualify.workload(args, Path(tmp), "balanced")
            self.assertTrue(res["passed"])
            self.assertEqual(res["sessions"], 1)
            self.assertEqual(res["temperature"], 1.0)
            comp_reqs = [b for _, p, b in srv.requests if p == "/completion"]
            self.assertEqual(len(comp_reqs), 1)
            req = comp_reqs[0]
            self.assertEqual(req["temperature"], 1.0)
            self.assertEqual(req["top_p"], 1.0)
            self.assertEqual(req["top_k"], 0)
            self.assertEqual(req["min_p"], 0.0)
            self.assertEqual(req["seed"], 42)

    def test_compare_skips_greedy_equality_when_temp_positive(self):
        def make_balanced(temp, tokens, tps):
            return {
                "passed": True, "sessions": 2, "temperature": temp,
                "common_decode": {"tokens_per_second": tps},
                "wall_tokens_per_second": tps * 0.9,
                "median_ttft_ms": 12.0, "max_ttft_ms": 15.0,
                "tokens_by_slot": tokens,
            }

        def make_long(ttft_ms):
            return {
                "passed": True, "retrieval_correct": True, "sessions": 1,
                "reader_ttft_ms": ttft_ms,
                "reader_aggregate_peer_tokens_per_second": None,
                "overlapping_delivery_gaps": {"count": 0, "p95_ms": None, "max_ms": None},
            }

        non_greedy = {
            "host": {"balanced": make_balanced(1.0, [[1, 2, 3], [4, 5, 6]], 100.0), "long": make_long(500.0)},
            "engine": {"balanced": make_balanced(1.0, [[9, 8, 7], [6, 5, 4]], 110.0), "long": make_long(450.0)},
        }
        cmp_ng = qualify.compare(non_greedy)
        self.assertTrue(cmp_ng["engine"]["greedy_token_comparison_skipped"])
        self.assertNotIn("first_different_decode_position_by_slot", cmp_ng["engine"])
        self.assertAlmostEqual(cmp_ng["engine"]["ratio_to_host"]["balanced_decode_tps"], 1.1)
        self.assertAlmostEqual(cmp_ng["engine"]["ratio_to_host"]["reader_ttft_ms"], 0.9)
        self.assertTrue(cmp_ng["engine"]["structural_validity"]["balanced"]["all_streams_non_empty"])
        self.assertTrue(cmp_ng["engine"]["structural_validity"]["long"]["retrieval_correct"])

        greedy = {
            "host": {"balanced": make_balanced(0.0, [[1, 2, 3], [4, 5, 6]], 100.0)},
            "engine": {"balanced": make_balanced(0.0, [[1, 9, 3], [4, 5, 6]], 105.0)},
        }
        cmp_g = qualify.compare(greedy)
        self.assertNotIn("greedy_token_comparison_skipped", cmp_g["engine"])
        self.assertEqual(cmp_g["engine"]["first_different_decode_position_by_slot"], [1, None])

    def test_chat_effort_stays_deterministic(self):
        body = qualify.effort_request("chat/completions", "inkling", [{"role": "user", "content": "hi"}], "high", 64)
        self.assertEqual(body["temperature"], 0)

    def test_long_phase_single_session_and_dry_run_report(self):
        def handle(handler, method, path, body):
            if path == "/apply-template":
                send_json(handler, {"prompt": body["messages"][0]["content"]})
                return
            if path == "/tokenize":
                text = body["content"]
                send_json(handler, {"tokens": list(range(1, max(2, len(text.split()) + 1)))})
                return
            if path == "/completion":
                handler.send_response(200)
                handler.end_headers()
                ev = {"content": "OPAL-5837 MICA-6249", "tokens": [55], "stop": False}
                handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                done = {"content": "", "tokens": [], "stop": True, "truncated": False,
                        "timings": {"prompt_n": len(body["prompt"]), "cache_n": 0, "predicted_n": 1}}
                handler.wfile.write(b"data: " + json.dumps(done).encode() + b"\n\n")

        with MockServer(handle) as srv, tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                port=srv.httpd.server_port, sessions=1, reader_tokens=1024, reader_output_tokens=1,
                peer_prompt=65536, peer_tokens=64, timeout=10,
                temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, seed=42,
            )
            res = qualify.workload(args, Path(tmp), "long")
            self.assertTrue(res["passed"])
            self.assertTrue(res["retrieval_correct"])
            self.assertEqual(res["sessions"], 1)
            self.assertEqual(res["peers_spanning_reader"], 0)
            comp_reqs = [b for _, p, b in srv.requests if p == "/completion"]
            self.assertEqual(comp_reqs[0]["temperature"], 1.0)
            self.assertEqual(comp_reqs[0]["top_k"], 0)

            dry = qualify.parse_args([
                "--out", str(Path(tmp) / "dry"), "--dry-run", "--sessions", "8",
                "--reader-tokens", "131072", "--peer-prompt", "65536",
                "--draft-sampling", "probabilistic", "--routes", "host",
            ])
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = qualify.supervise(dry)
            self.assertEqual(rc, 0)
            doc = json.loads(buf.getvalue())
            self.assertEqual(doc["sessions"], 8)
            self.assertEqual(doc["cold_reader"], 131072)
            self.assertEqual(doc["peer_prompt"], 65536)
            self.assertEqual(doc["draft_sampling"], "probabilistic")
            self.assertEqual(doc["sampling"]["temperature"], 1.0)


class MixedPrefillRealWorldTest(unittest.TestCase):
    def test_sessions_one_and_non_greedy_payload(self):
        def handle(handler, method, path, body):
            if path == "/tokenize":
                send_json(handler, {"tokens": [10, 11, 12, 13, 14, 15, 16, 17]})
                return
            if path == "/completion":
                handler.send_response(200)
                handler.end_headers()
                ev = {"content": "OPAL-5837 MICA-6249", "tokens": [42], "stop": False}
                handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                done = {"content": "", "tokens": [], "stop": True, "truncated": False,
                        "timings": {"prompt_n": len(body["prompt"]), "cache_n": 0, "predicted_n": 1}}
                handler.wfile.write(b"data: " + json.dumps(done).encode() + b"\n\n")

        with MockServer(handle) as srv:
            args = SimpleNamespace(
                url=srv.url, sessions=1, reader_tokens=64, reader_output_tokens=1,
                peer_prompt=32, peer_tokens=32, warm_chunks=2, check_restore=False,
                timeout=10, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, seed=77,
            )
            res = mixed_prefill.measure(args)
            self.assertEqual(res["sessions"], 1)
            self.assertEqual(res["peers"], [])
            self.assertEqual(res["peers_spanning_reader"], 0)
            self.assertIsNone(res["reader_aggregate_peer_tokens_per_second"])
            self.assertIsNone(res["warm_median_peer_tokens_per_second"])
            comp_reqs = [b for _, p, b in srv.requests if p == "/completion"]
            self.assertEqual(len(comp_reqs), 1)
            self.assertEqual(comp_reqs[0]["temperature"], 1.0)
            self.assertEqual(comp_reqs[0]["top_p"], 1.0)
            self.assertEqual(comp_reqs[0]["top_k"], 0)
            self.assertEqual(comp_reqs[0]["min_p"], 0.0)
            self.assertEqual(comp_reqs[0]["seed"], 77)

    def test_compare_restore_stays_greedy(self):
        def handle(handler, method, path, body):
            if path == "/completion":
                cached = len(body["prompt"]) - 18 if body["cache_prompt"] and body["id_slot"] in (1, 3) else 0
                send_json(handler, {
                    "tokens": [7], "truncated": False,
                    "timings": {"prompt_n": len(body["prompt"]) - cached, "cache_n": cached},
                    "completion_probabilities": [{"top_logprobs": [{"id": i, "logprob": -0.1 * i} for i in range(32)]}],
                })

        with MockServer(handle) as srv:
            args = SimpleNamespace(
                url=srv.url, reader_tokens=32, timeout=10,
                temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, seed=42,
            )
            mixed_prefill.compare_restore(args, [1, 2, 3, 4, 5])
            comp_reqs = [b for _, p, b in srv.requests if p == "/completion"]
            self.assertTrue(all(r["temperature"] == 0 for r in comp_reqs))


class ChurnRealWorldTest(unittest.TestCase):
    def test_cli_flags_and_sessions_handling(self):
        a = churn.parse_args([])
        self.assertEqual(a.temperature, 1.0)
        self.assertEqual(a.top_p, 1.0)
        self.assertEqual(a.top_k, 0)
        self.assertEqual(a.min_p, 0.0)
        self.assertEqual(a.seed, 42)
        self.assertEqual(a.conversations, 80)
        self.assertIsNone(a.sessions)

        b = churn.parse_args(["--sessions", "8", "--prompt-min", "240000", "--prompt-max", "245760"])
        self.assertEqual(b.sessions, 8)
        self.assertEqual(b.conversations, 8)
        self.assertEqual(b.prompt_min, 240000)
        self.assertEqual(b.prompt_max, 245760)

        c = churn.parse_args(["--conversations", "80", "--sessions", "23"])
        self.assertEqual(c.conversations, 80)
        self.assertEqual(c.sessions, 23)

    def test_conversation_forwards_sampling_params(self):
        def handle(handler, method, path, body):
            handler.send_response(200)
            handler.end_headers()
            ev = {"choices": [{"delta": {"content": "ok"}}],
                  "timings": {"prompt_n": 32, "cache_n": 0, "predicted_n": 1}}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle) as srv:
            args = churn.parse_args([
                "--url", srv.url, "--sessions", "1", "--prompt-min", "32", "--prompt-max", "32",
                "--grow", "8", "--gap-min", "0.05", "--gap-max", "0.05", "--start-spread", "0",
                "--seconds", "0.2", "--temperature", "1.0", "--top-p", "1.0", "--top-k", "0",
                "--min-p", "0.0", "--seed", "42",
            ])
            results, lock = [], threading.Lock()
            url = churn.urllib.parse.urlparse(srv.url)
            t = threading.Thread(target=churn.conversation,
                                 args=(0, args, url, "sys", results, time.time() + 0.02, lock, threading.Semaphore(1)))
            t.start()
            t.join(timeout=10)
            self.assertGreaterEqual(len(results), 1)
            body = srv.requests[0][2]
            self.assertEqual(body["temperature"], 1.0)
            self.assertEqual(body["top_p"], 1.0)
            self.assertEqual(body["top_k"], 0)
            self.assertEqual(body["min_p"], 0.0)
            self.assertEqual(body["seed"], 42)


class SearchRealWorldTest(unittest.TestCase):
    def test_cache_key_isolation_for_sessions_temp_and_draft_sampling(self):
        base = SimpleNamespace(depths="65536", context=0, tokens=192, rounds=3, temperature=1.0)
        k_23_t1_g = search.key_of("b1", {}, search.measurement_of(base, 23, "greedy"))
        k_8_t1_g = search.key_of("b1", {}, search.measurement_of(base, 8, "greedy"))
        k_1_t1_g = search.key_of("b1", {}, search.measurement_of(base, 1, "greedy"))
        k_23_t1_p = search.key_of("b1", {}, search.measurement_of(base, 23, "probabilistic"))
        t0 = SimpleNamespace(depths="65536", context=0, tokens=192, rounds=3, temperature=0.0)
        k_23_t0_g = search.key_of("b1", {}, search.measurement_of(t0, 23, "greedy"))

        keys = [k_23_t1_g, k_8_t1_g, k_1_t1_g, k_23_t1_p, k_23_t0_g]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(k_23_t1_g, search.key_of("b1", {}, search.measurement_of(base, 23, "greedy")))

    def test_run_trials_jsonl_cache_isolation_end_to_end(self):
        stand_in = (
            "#!/usr/bin/env python3\n"
            "import json, os, sys, time\n"
            "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
            "if '--help' in sys.argv:\n"
            "    print('--prompt-chunk N'); raise SystemExit(0)\n"
            "with open(os.environ['MOCK_LAUNCHES'], 'a') as f: f.write('1\\n')\n"
            "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
            "class H(BaseHTTPRequestHandler):\n"
            "    protocol_version = 'HTTP/1.0'\n"
            "    def log_message(self, *_): pass\n"
            "    def reply(self, d):\n"
            "        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(d).encode())\n"
            "    def do_GET(self): self.reply({'status': 'ok'})\n"
            "    def do_POST(self):\n"
            "        b = json.loads(self.rfile.read(int(self.headers['Content-Length'])))\n"
            "        if self.path == '/apply-template': return self.reply({'prompt': b['messages'][0]['content']})\n"
            "        if self.path == '/tokenize': return self.reply({'tokens': list(range(len(b['content'].split())))})\n"
            "        self.send_response(200); self.end_headers()\n"
            "        for i in range(b['n_predict']):\n"
            "            time.sleep(0.002)\n"
            "            self.wfile.write(b'data: ' + json.dumps({'content': 'x', 'tokens': [i], 'stop': False}).encode() + b'\\n\\n')\n"
            "            self.wfile.flush()\n"
            "        t = {'predicted_n': b['n_predict'], 'prompt_n': len(b['prompt']), 'cache_n': 0, 'draft_n': 2, 'draft_n_accepted': 1}\n"
            "        self.wfile.write(b'data: ' + json.dumps({'content': '', 'tokens': [], 'stop': True, 'timings': t}).encode() + b'\\n\\n')\n"
            "ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srv = root / "llama-server"
            srv.write_text(stand_in)
            srv.chmod(0o755)
            launches = root / "launches"
            out = root / "out"
            env = {k: v for k, v in os.environ.items() if not k.startswith("MLFLOW_")}
            env["MOCK_LAUNCHES"] = str(launches)

            def run_one(*extra):
                cmd = [
                    sys.executable, search.__file__, "run", "--baseline", "--profile", "tensor-4",
                    "--server", str(srv), "--port", "18123", "--tokens", "6", "--rounds", "1",
                    "--warm-rounds", "0", "--tuned", os.devnull, "--out", str(out), *extra,
                ]
                res = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr)

            run_one("--sessions", "1", "--temperature", "1.0", "--draft-sampling", "greedy")
            run_one("--sessions", "2", "--temperature", "1.0", "--draft-sampling", "greedy")
            run_one("--sessions", "1", "--temperature", "0.0", "--draft-sampling", "greedy")
            run_one("--sessions", "1", "--temperature", "1.0", "--draft-sampling", "probabilistic")
            # Repeat first run: must reuse cached trial without launching server again.
            run_one("--sessions", "1", "--temperature", "1.0", "--draft-sampling", "greedy")

            trials = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
            self.assertEqual(len(trials), 4)
            self.assertEqual(len({t["key"] for t in trials}), 4)
            self.assertEqual(len(launches.read_text().splitlines()), 4)
            self.assertEqual([t["sessions"] for t in trials], [1, 2, 1, 1])
            self.assertEqual([t["draft_sampling"] for t in trials], ["greedy", "greedy", "greedy", "probabilistic"])

    def test_space_includes_draft_sampling_and_cli_parses_sessions(self):
        self.assertEqual(search.SPACE["--draft-sampling"], ["greedy", "probabilistic"])
        for val in search.SPACE["--draft-sampling"]:
            serve.make_plan(serve.arguments([
                "--profile", "tensor-4", "--draft", "--tuned", os.devnull,
                *serve.option_words("--draft-sampling", val),
            ]))
        opts = search.arguments(["run", "--out", "/tmp/s", "--sessions", "8", "--draft-sampling", "probabilistic"])
        self.assertEqual(opts.sessions, 8)
        self.assertEqual(opts.draft_sampling, "probabilistic")

    def test_prompts_multi_window_density_across_large_context(self):
        tokenize_calls = []

        def fake_post(_url, route, body, timeout=60):
            if route == "/apply-template":
                return {"prompt": body["messages"][0]["content"]}
            if route == "/tokenize":
                text = body["content"]
                tokenize_calls.append(len(text))
                # Variable token density: whitespace-like in first 20k chars (8 chars/tok), denser later (2 chars/tok).
                n_tok = 0
                for ch in text:
                    n_tok += 1 if ch == "D" else 0
                # Fallback if not synthetic marker: 4 chars/tok
                if n_tok == 0:
                    n_tok = max(1, len(text) // 4)
                else:
                    n_tok = max(1, n_tok // 2 + (len(text) - n_tok) // 8)
                return {"tokens": [1] * n_tok}
            raise AssertionError(route)

        synthetic_source = ("S" * 25000) + ("D" * 250000)
        with mock.patch.object(search, "post", side_effect=fake_post):
            with mock.patch("pathlib.Path.glob", return_value=[SimpleNamespace(read_text=lambda: synthetic_source)]):
                rows = search.prompts("http://fake", 1, context=65536)
        self.assertEqual(len(rows), 1)
        # Multi-window density + calibration must keep token count close to 65536 (not ~200k from first-20k bias).
        self.assertAlmostEqual(len(rows[0]), 65536, delta=2500)
        # Confirmed more than one 20k density window was sampled.
        self.assertGreater(sum(1 for n in tokenize_calls if n == 20000), 1)


class CcTurnsBenchTest(unittest.TestCase):
    def test_payload_and_target_ctx_shared_prefix_padding(self):
        args = cc_turns_bench.parse_args(["--sessions-file", "/tmp/s.jsonl", "--out", "/tmp/o.json",
                                          "--target-ctx-tokens", "65536"])
        self.assertEqual(args.temperature, 1.0)
        self.assertEqual(args.top_p, 1.0)
        self.assertEqual(args.top_k, 0)
        self.assertEqual(args.min_p, 0.0)
        self.assertEqual(args.target_ctx_tokens, 65536)

        payload = cc_turns_bench.build_turn_payload("m", [], [], 128, 42)
        self.assertEqual(payload["temperature"], 1.0)
        self.assertEqual(payload["top_p"], 1.0)
        self.assertEqual(payload["top_k"], 0)
        self.assertEqual(payload["min_p"], 0.0)

        sessions = [
            {"task_id": "t0", "tools": [], "cuts": [
                [{"role": "system", "content": "shared sys\nRecent commits: aaa"}, {"role": "user", "content": "u0"}],
                [{"role": "system", "content": "shared sys\nRecent commits: aaa"}, {"role": "user", "content": "u0"},
                 {"role": "assistant", "content": "a0"}, {"role": "user", "content": "u1"}],
            ]},
            {"task_id": "t1", "tools": [], "cuts": [
                [{"role": "system", "content": "shared sys\nRecent commits: bbb"}, {"role": "user", "content": "v0"}],
            ]},
        ]
        pad = cc_turns_bench.apply_target_ctx_padding(sessions, 4096)
        self.assertGreater(pad, 3500)
        s0_t0 = sessions[0]["cuts"][0][0]["content"]
        s0_t1 = sessions[0]["cuts"][1][0]["content"]
        s1_t0 = sessions[1]["cuts"][0][0]["content"]
        # Identical shared prefix precedes the per-session trailing commit hash.
        self.assertEqual(s0_t0, s0_t1)
        prefix_len = len(s0_t0) - len("Recent commits: aaa")
        self.assertEqual(s0_t0[:prefix_len], s1_t0[:prefix_len])
        self.assertTrue(s0_t0.endswith("Recent commits: aaa"))
        self.assertTrue(s1_t0.endswith("Recent commits: bbb"))

    def test_run_level_forwards_top_k_and_min_p(self):
        def handle(handler, method, path, body):
            handler.send_response(200)
            handler.end_headers()
            ev = {"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}],
                  "timings": {"prompt_n": 10, "cache_n": 0, "predicted_n": 1, "predicted_ms": 5.0}}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle) as srv:
            sessions = [{"task_id": "t0", "tools": [], "cuts": [[{"role": "user", "content": "hello"}]]}]
            summ, _ = cc_turns_bench.run_level(srv.url, "inkling", sessions, 1, 1, 16, 0.0, 42,
                                               temperature=1.0, top_p=1.0, top_k=0, min_p=0.0)
            self.assertEqual(summ["total_turns"], 1)
            req = srv.requests[0][2]
            self.assertEqual(req["temperature"], 1.0)
            self.assertEqual(req["top_p"], 1.0)
            self.assertEqual(req["top_k"], 0)
            self.assertEqual(req["min_p"], 0.0)


class LongCtxBenchTest(unittest.TestCase):
    def test_defaults_and_sweep_parsing(self):
        args = long_ctx_bench.parse_args([
            "--url", "http://127.0.0.1:8103", "--model", "m", "--out", "/tmp/l.json",
            "--levels", "1,8,23", "--contexts", "64,128,240",
        ])
        self.assertEqual(args.temperature, 1.0)
        self.assertEqual(args.top_p, 1.0)
        self.assertEqual(args.top_k, 0)
        self.assertEqual(args.min_p, 0.0)
        self.assertEqual(args.seed, 42)
        self.assertEqual(len(args.plan), 9)
        self.assertEqual(args.plan[0], {"concurrency": 1, "context_k": 64, "shared_k": 60, "unique_k": 4})
        self.assertEqual(args.plan[-1], {"concurrency": 23, "context_k": 240, "shared_k": 236, "unique_k": 4})

        pure_unique = long_ctx_bench.build_sweep_plan(8, shared_k=0, unique_k=4, levels="1,8", contexts="64,128")
        self.assertEqual(pure_unique[0], {"concurrency": 1, "context_k": 64, "shared_k": 0, "unique_k": 64})
        self.assertEqual(pure_unique[-1], {"concurrency": 8, "context_k": 128, "shared_k": 0, "unique_k": 128})

    def test_full_assistant_history_itl_and_spec_metrics(self):
        long_reply = "A" * 160 + " END_OF_FULL_TURN0_REPLY"
        metrics_state = {"draft_tokens": 100.0, "accepted_tokens": 50.0, "drafts": 20.0, "pos0": 30.0, "pos1": 20.0}

        def handle(handler, method, path, body):
            if path == "/metrics":
                text = (
                    f"llamacpp:spec_decode_num_draft_tokens_total {metrics_state['draft_tokens']}\n"
                    f"llamacpp:spec_decode_num_accepted_tokens_total {metrics_state['accepted_tokens']}\n"
                    f"llamacpp:spec_decode_num_drafts_total {metrics_state['drafts']}\n"
                    f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="0"}} {metrics_state["pos0"]}\n'
                    f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="1"}} {metrics_state["pos1"]}\n'
                )
                send_text(handler, text)
                return
            if path == "/v1/chat/completions":
                is_turn1 = len(body["messages"]) > 2
                metrics_state["draft_tokens"] += 14.0 if is_turn1 else 7.0
                metrics_state["accepted_tokens"] += 10.0 if is_turn1 else 4.0
                metrics_state["drafts"] += 2.0 if is_turn1 else 1.0
                metrics_state["pos0"] += 2.0 if is_turn1 else 1.0
                metrics_state["pos1"] += 2.0 if is_turn1 else 1.0
                handler.send_response(200)
                handler.end_headers()
                pieces = [long_reply[:60], long_reply[60:120], long_reply[120:]] if not is_turn1 else ["def ", "test_", "ok(): pass"]
                for piece in pieces:
                    time.sleep(0.002)
                    ev = {"choices": [{"delta": {"content": piece}}]}
                    handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                    handler.wfile.flush()
                done = {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "timings": {"prompt_n": 20 if is_turn1 else 1000, "cache_n": 1000 if is_turn1 else 0,
                                "predicted_n": len(pieces), "prompt_ms": 5.0, "predicted_ms": 10.0},
                }
                handler.wfile.write(b"data: " + json.dumps(done).encode() + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle) as srv, tempfile.TemporaryDirectory() as tmp:
            args = long_ctx_bench.parse_args([
                "--url", srv.url, "--model", "inkling", "--concurrency", "1",
                "--shared-k", "1", "--unique-k", "0", "--turn0-tokens", "3", "--turn1-tokens", "3",
                "--out", str(Path(tmp) / "out.json"),
            ])
            summary = long_ctx_bench.run_point(args, 1, 1, 0)
            chat_reqs = [b for _, p, b in srv.requests if p == "/v1/chat/completions"]
            self.assertEqual(len(chat_reqs), 2)
            # Verify non-greedy defaults in payload.
            self.assertEqual(chat_reqs[0]["temperature"], 1.0)
            self.assertEqual(chat_reqs[0]["top_p"], 1.0)
            self.assertEqual(chat_reqs[0]["top_k"], 0)
            self.assertEqual(chat_reqs[0]["min_p"], 0.0)
            self.assertEqual(chat_reqs[0]["seed"], 42)
            # Turn 1 must receive the FULL Turn 0 assistant message (not truncated to last 80 chars).
            turn1_assistant = chat_reqs[1]["messages"][2]
            self.assertEqual(turn1_assistant["role"], "assistant")
            self.assertEqual(turn1_assistant["content"], long_reply)
            # Verify ITL percentiles and spec-decode accept deltas.
            self.assertGreater(summary["turn1"]["itl_p50_ms"], 0.0)
            self.assertGreaterEqual(summary["turn1"]["itl_p99_ms"], summary["turn1"]["itl_p95_ms"])
            spec1 = summary["turn1"]["spec_decode"]
            self.assertEqual(spec1["draft_tokens"], 14.0)
            self.assertEqual(spec1["accepted_tokens"], 10.0)
            self.assertEqual(spec1["drafts"], 2.0)
            self.assertAlmostEqual(spec1["accept_rate"], 10.0 / 14.0, places=4)
            self.assertAlmostEqual(spec1["accept_len"], 6.0, places=4)
            self.assertEqual(spec1["accepted_per_pos"], {"0": 2.0, "1": 2.0})

    def test_build_assistant_turn_preserves_reasoning(self):
        msg = long_ctx_bench.build_assistant_turn({"assistant_text": "answer", "assistant_reasoning": "think"})
        self.assertEqual(msg, {"role": "assistant", "content": "answer", "reasoning_content": "think"})


if __name__ == "__main__":
    unittest.main()
