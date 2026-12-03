"""Unit tests for real-world non-greedy, multi-session, long-context Inkling 2 benchmarks."""
import http.client
import http.server
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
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
import sweep_kernels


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

    def test_semaphore_waiter_rechecks_deadline_after_acquire(self):
        def handle(handler, method, path, body):
            handler.send_response(200)
            handler.end_headers()
            ev = {"choices": [{"delta": {"content": "ok"}}],
                  "timings": {"prompt_n": 16, "cache_n": 0, "predicted_n": 1}}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle) as srv:
            args = churn.parse_args([
                "--url", srv.url, "--sessions", "1", "--prompt-min", "16", "--prompt-max", "16",
                "--grow", "4", "--gap-min", "0", "--gap-max", "0", "--start-spread", "0",
                "--seconds", "0.05",
            ])
            sem = threading.Semaphore(1)
            sem.acquire()  # Hold the slot until after the deadline expires.
            results, lock = [], threading.Lock()
            url = churn.urllib.parse.urlparse(srv.url)
            t_end = time.time() + 0.05
            t = threading.Thread(target=churn.conversation,
                                 args=(0, args, url, "sys", results, t_end, lock, sem))
            t.start()
            time.sleep(0.08)
            sem.release()
            t.join(timeout=5)
            self.assertFalse(t.is_alive())
            self.assertEqual(results, [])
            self.assertEqual(srv.requests, [])


class SearchRealWorldTest(unittest.TestCase):
    def test_cache_key_isolation_for_sessions_temp_and_draft_sampling(self):
        base = SimpleNamespace(depths="65536", context=0, tokens=192, rounds=3, warm_rounds=1, temperature=1.0)
        k_23_t1_g = search.key_of("b1", {}, search.measurement_of(base, 23, "greedy"))
        k_8_t1_g = search.key_of("b1", {}, search.measurement_of(base, 8, "greedy"))
        k_1_t1_g = search.key_of("b1", {}, search.measurement_of(base, 1, "greedy"))
        k_23_t1_p = search.key_of("b1", {}, search.measurement_of(base, 23, "probabilistic"))
        t0 = SimpleNamespace(depths="65536", context=0, tokens=192, rounds=3, warm_rounds=1, temperature=0.0)
        k_23_t0_g = search.key_of("b1", {}, search.measurement_of(t0, 23, "greedy"))
        # Fix 4 (pass 6): warm_rounds changes must produce a distinct cache key.
        w0 = SimpleNamespace(depths="65536", context=0, tokens=192, rounds=3, warm_rounds=0, temperature=1.0)
        k_23_w0_g = search.key_of("b1", {}, search.measurement_of(w0, 23, "greedy"))

        keys = [k_23_t1_g, k_8_t1_g, k_1_t1_g, k_23_t1_p, k_23_t0_g, k_23_w0_g]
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

            # Fix 3 (pass 4): --knob=--slots=2 without --sessions must key by candidate -np (2),
            # not baseline -np, and never collide with an explicit --sessions 23 run.
            out_slots = root / "out_slots"
            cmd_slots = [
                sys.executable, search.__file__, "run", "--profile", "tensor-4",
                "--knob=--slots=2", "--option=--slots=3",
                "--server", str(srv), "--port", "18123", "--tokens", "6", "--rounds", "1",
                "--warm-rounds", "0", "--tuned", os.devnull, "--out", str(out_slots),
            ]
            res_slots = subprocess.run(cmd_slots, env=env, capture_output=True, text=True)
            self.assertEqual(res_slots.returncode, 0, res_slots.stderr)
            slot_trials = [json.loads(line) for line in (out_slots / "trials.jsonl").read_text().splitlines()]
            by_settings = {json.dumps(t["settings"], sort_keys=True): t for t in slot_trials}
            self.assertEqual(by_settings["{}"]["sessions"], 3)
            self.assertEqual(by_settings['{"--slots": "2"}']["sessions"], 2)
            # Explicit --sessions 3 with --knob=--slots=2 must compute a different key for {"--slots": "2"}
            # (cannot reuse the sessions=2 cached result; candidate fails validation 3 > 2 cleanly).
            cmd_slots_3 = [*cmd_slots, "--sessions", "3"]
            res_slots_3 = subprocess.run(cmd_slots_3, env=env, capture_output=True, text=True)
            self.assertEqual(res_slots_3.returncode, 0, res_slots_3.stderr)
            slot_trials_after = [json.loads(line) for line in (out_slots / "trials.jsonl").read_text().splitlines()]
            slots2_rows = [t for t in slot_trials_after if t["settings"] == {"--slots": "2"}]
            self.assertEqual(len(slots2_rows), 2)
            self.assertEqual([t["sessions"] for t in slots2_rows], [2, 3])
            self.assertNotEqual(slots2_rows[0]["key"], slots2_rows[1]["key"])
            self.assertIn("must be in 1..2", slots2_rows[1]["error"])

            # Fix 4 (pass 5): pinning --sessions 1 while changing --option=--slots=1 vs --option=--slots=4
            # must produce distinct cache keys (no collision across resolved server argv).
            out_opt = root / "out_opt"
            for opt_slots in ("1", "4"):
                cmd_opt = [
                    sys.executable, search.__file__, "run", "--baseline", "--profile", "tensor-4",
                    "--sessions", "1", f"--option=--slots={opt_slots}",
                    "--server", str(srv), "--port", "18123", "--tokens", "6", "--rounds", "1",
                    "--warm-rounds", "0", "--tuned", os.devnull, "--out", str(out_opt),
                ]
                res_opt = subprocess.run(cmd_opt, env=env, capture_output=True, text=True)
                self.assertEqual(res_opt.returncode, 0, res_opt.stderr)
            opt_trials = [json.loads(line) for line in (out_opt / "trials.jsonl").read_text().splitlines()]
            self.assertEqual(len(opt_trials), 2)
            self.assertNotEqual(opt_trials[0]["key"], opt_trials[1]["key"])

            # Fix 5 (pass 5): explicit --draft-sampling on search.py run is persisted into best.json
            # and faithfully applied by search.py apply into tuned.json.
            out_ds = root / "out_ds"
            tuned_ds = root / "tuned_ds.json"
            cmd_ds = [
                sys.executable, search.__file__, "run", "--baseline", "--profile", "tensor-4",
                "--sessions", "1", "--draft-sampling", "probabilistic",
                "--server", str(srv), "--port", "18123", "--tokens", "6", "--rounds", "1",
                "--warm-rounds", "0", "--tuned", os.devnull, "--out", str(out_ds),
            ]
            res_ds = subprocess.run(cmd_ds, env=env, capture_output=True, text=True)
            self.assertEqual(res_ds.returncode, 0, res_ds.stderr)
            best_ds = json.loads((out_ds / "best.json").read_text())
            self.assertEqual(best_ds["settings"].get("--draft-sampling"), "probabilistic")
            res_apply = subprocess.run(
                [sys.executable, search.__file__, "apply", "--profile", "tensor-4",
                 "--out", str(out_ds), "--tuned", str(tuned_ds)],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(res_apply.returncode, 0, res_apply.stderr)
            tuned_payload = json.loads(tuned_ds.read_text())
            self.assertEqual(tuned_payload["tensor-4"]["--draft-sampling"], "probabilistic")
            applied_argv, _ = serve.make_plan(serve.arguments([
                "--profile", "tensor-4", "--draft", "--tuned", str(tuned_ds),
            ]))
            idx = applied_argv.index("--spec-draft-sampling")
            self.assertEqual(applied_argv[idx + 1], "probabilistic")

            # Fix 9 (pass 8) + Fix 2 (pass 9): conflicting --draft-sampling vs --option or --knob fails before launch.
            out_conflict = root / "out_conflict"
            for conflict_opts in (
                ["--option=--draft-sampling=greedy"],
                ["--option=--draft-sampling", "--option=greedy"],
                ["--knob=--draft-sampling=greedy,probabilistic"],
            ):
                cmd_conflict = [
                    sys.executable, search.__file__, "run", "--profile", "tensor-4",
                    "--sessions", "1", "--draft-sampling", "probabilistic", *conflict_opts,
                    "--server", str(srv), "--port", "18123", "--tokens", "6", "--rounds", "1",
                    "--warm-rounds", "0", "--tuned", os.devnull, "--out", str(out_conflict),
                ]
                res_conflict = subprocess.run(cmd_conflict, env=env, capture_output=True, text=True)
                self.assertEqual(res_conflict.returncode, 2)
                self.assertIn("conflicting --draft-sampling", res_conflict.stderr)
                self.assertFalse((out_conflict / "best.json").exists())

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
            summ, rows = cc_turns_bench.run_level(srv.url, "inkling", sessions, 1, 1, 16, 0.0, 42,
                                                  temperature=1.0, top_p=1.0, top_k=0, min_p=0.0)
            self.assertEqual(summ["total_turns"], 1)
            self.assertEqual(summ["completed_turns"], 1)
            self.assertEqual(summ["error_turns"], 0)
            self.assertIn("icl_p50_ms", summ)
            self.assertNotIn("itl_p50_ms", summ)
            self.assertIn("inter_chunk_ms", rows[0])
            req = srv.requests[0][2]
            self.assertEqual(req["temperature"], 1.0)
            self.assertEqual(req["top_p"], 1.0)
            self.assertEqual(req["top_k"], 0)
            self.assertEqual(req["min_p"], 0.0)

    def test_parallel_tool_results_match_by_id_before_fifo(self):
        raw = [
            {"role": "user", "content": "check files"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "inspect files before answering",
                "tool_calls": [
                    {"id": "call_A", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a.py"}}},
                    {"id": "call_B", "type": "function", "function": {"name": "run_tests", "arguments": {"target": "t"}}},
                    {"id": "call_C", "type": "function", "function": {"name": "grep", "arguments": {"pattern": "x"}}},
                    {"id": "call_D", "type": "function", "function": {"name": "stat", "arguments": {"path": "d.py"}}},
                ],
            },
            # Out-of-order parallel tool results lacking explicit name, plus id-less and unmatched-id fallbacks.
            {"role": "tool", "tool_call_id": "call_B", "content": "tests ok"},
            {"role": "tool", "tool_call_id": "call_A", "content": "file body"},
            {"role": "tool", "content": "grep match"},
            {"role": "tool", "tool_call_id": "orphan_unmatched", "name": "run_tests", "content": "stat ok"},
            {"role": "assistant", "content": "done", "reasoning_content": ""},
        ]
        norm = cc_turns_bench.normalize_messages(raw)
        # Fix 8 (pass 8): non-empty assistant reasoning_content is preserved; empty is omitted.
        self.assertEqual(norm[1]["reasoning_content"], "inspect files before answering")
        self.assertNotIn("reasoning_content", norm[6])
        self.assertEqual(norm[2]["tool_call_id"], "call_B")
        self.assertEqual(norm[2]["name"], "run_tests")
        self.assertEqual(norm[3]["tool_call_id"], "call_A")
        self.assertEqual(norm[3]["name"], "read_file")
        self.assertEqual(norm[4]["tool_call_id"], "call_C")
        self.assertEqual(norm[4]["name"], "grep")
        # Unmatched tool_call_id must overwrite BOTH id and mismatched name from the popped pending call.
        self.assertEqual(norm[5]["tool_call_id"], "call_D")
        self.assertEqual(norm[5]["name"], "stat")

    def test_list_of_parts_system_content_padding(self):
        sessions = [
            {"task_id": "p0", "tools": [], "cuts": [
                [{"role": "system", "content": [{"type": "text", "text": "part sys A"}]},
                 {"role": "user", "content": "u0"}],
                [{"role": "system", "content": [{"type": "text", "text": "part sys A"}]},
                 {"role": "user", "content": "u0"}, {"role": "assistant", "content": "a0"},
                 {"role": "user", "content": "u1"}],
            ]},
            {"task_id": "p1", "tools": [], "cuts": [
                [{"role": "system", "content": [{"type": "image_url", "image_url": {"url": "x"}}]},
                 {"role": "user", "content": "v0"}],
            ]},
        ]
        pad = cc_turns_bench.apply_target_ctx_padding(sessions, 4096)
        self.assertGreater(pad, 3500)
        # Same list-of-parts system content deduplicates across turns without unhashable list error.
        self.assertIs(sessions[0]["cuts"][0][0], sessions[0]["cuts"][1][0])
        c0 = sessions[0]["cuts"][0][0]["content"]
        self.assertIsInstance(c0, list)
        self.assertTrue(c0[0]["text"].startswith("# Shared repository context snapshot"))
        self.assertTrue(c0[0]["text"].endswith("part sys A"))
        # Non-text first part gets a prepended text part.
        c1 = sessions[1]["cuts"][0][0]["content"]
        self.assertEqual(c1[0]["type"], "text")
        self.assertTrue(c1[0]["text"].startswith("# Shared repository context snapshot"))
        self.assertEqual(c1[1]["type"], "image_url")

    def test_strict_tool_call_validation(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "limit": {"type": "integer"},
                            "ratio": {"type": "number"},
                            "flag": {"type": "boolean"},
                            "tags": {"type": "array"},
                            "meta": {"type": "object"},
                            "mode": {"type": "string", "enum": ["fast", "full"]},
                            "level": {"type": "integer", "enum": [0, 1]},
                            "note": {"type": ["string", "null"]},
                            "edits": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {"path": {"type": "string"}, "line": {"type": "integer"}},
                                    "required": ["path"],
                                },
                            },
                            "cfg": {
                                "type": "object",
                                "properties": {"host": {"type": "string"}, "port": {"type": "integer"}},
                                "required": ["host", "port"],
                            },
                            "pair": {
                                "type": "array",
                                "prefixItems": [{"type": "string"}, {"type": "integer"}],
                                "items": False,
                            },
                            "target": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                            "one": {"oneOf": [{"type": "integer"}, {"type": "string"}]},
                            "strict_obj": {
                                "type": "object",
                                "properties": {"a": {"type": "string"}},
                                "additionalProperties": False,
                            },
                            "typed_map": {
                                "type": "object",
                                "properties": {"name": {"type": "string"}},
                                "additionalProperties": {"type": "integer"},
                                "minProperties": 1,
                                "maxProperties": 2,
                            },
                            "version": {"const": 2},
                            "bounded": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 10,
                            },
                            "exclusive": {
                                "type": "number",
                                "exclusiveMinimum": 0.0,
                                "exclusiveMaximum": 1.0,
                                "multipleOf": 0.1,
                            },
                            "slug": {
                                "type": "string",
                                "minLength": 2,
                                "maxLength": 6,
                                "pattern": "^[a-z]+$",
                            },
                            "uniq": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 3,
                                "uniqueItems": True,
                            },
                        },
                        "required": ["path"],
                    },
                },
            },
            {"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}},
            {
                "type": "function",
                "function": {
                    "name": "ref_tool",
                    "parameters": {
                        "type": "object",
                        "$defs": {
                            "Port": {"type": "integer", "minimum": 1, "maximum": 65535},
                            "Node": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "integer"},
                                    "child": {"$ref": "#/$defs/Node"},
                                },
                                "required": ["id"],
                            },
                            "CycleA": {"$ref": "#/$defs/CycleB"},
                            "CycleB": {"$ref": "#/$defs/CycleA"},
                        },
                        "definitions": {
                            "Tag": {"type": "string", "minLength": 2},
                        },
                        "properties": {
                            "port": {"$ref": "#/$defs/Port"},
                            "tag": {"$ref": "#/definitions/Tag"},
                            "tree": {"$ref": "#/$defs/Node"},
                            "cyclic": {"$ref": "#/$defs/CycleA"},
                            "broken": {"$ref": "#/$defs/Missing"},
                            "external": {"$ref": "https://example.com/schema.json"},
                        },
                    },
                },
            },
        ]
        valid, invalid = cc_turns_bench.validate_tool_calls({
            # Valid cases:
            0: {"name": "read_file", "arguments": json.dumps({
                "path": "x.py", "limit": 10, "ratio": 0.5, "flag": True,
                "tags": ["a"], "meta": {"k": 1}, "mode": "fast", "level": 1, "note": None,
                "edits": [{"path": "b.py", "line": 4}],
                "cfg": {"host": "localhost", "port": 8080},
                "pair": ["k", 2], "target": "ok", "one": 7,
                "strict_obj": {"a": "ok"},
                "typed_map": {"name": "m", "extra_count": 3},
                "version": 2, "bounded": 5, "exclusive": 0.3,
                "slug": "abc", "uniq": [1, True, "a"],
            })},
            1: {"name": "ping", "arguments": ""},  # No required fields: empty args valid.
            # Invalid cases:
            2: {"name": "", "arguments": '{"path": "x.py"}'},
            3: {"name": "undeclared_tool", "arguments": '{"x": 1}'},
            4: {"name": "read_file", "arguments": "[1, 2, 3]"},
            5: {"name": "read_file", "arguments": '"just a string"'},
            6: {"name": "read_file", "arguments": "{malformed"},
            7: {"name": "read_file", "arguments": "{}"},  # Missing required field path.
            8: {"name": "read_file", "arguments": '{"path": 42}'},  # Wrong type for string.
            9: {"name": "read_file", "arguments": '{"path": "a.py", "limit": true}'},  # bool is not integer.
            10: {"name": "read_file", "arguments": '{"path": "a.py", "ratio": false}'},  # bool is not number.
            11: {"name": "read_file", "arguments": '{"path": "a.py", "flag": "true"}'},  # Wrong boolean type.
            12: {"name": "read_file", "arguments": '{"path": "a.py", "tags": "not_array"}'},  # Wrong array type.
            13: {"name": "read_file", "arguments": '{"path": "a.py", "meta": [1, 2]}'},  # Wrong object type.
            14: {"name": "read_file", "arguments": '{"path": "a.py", "mode": "unknown"}'},  # Invalid enum.
            15: {"name": "read_file", "arguments": '{"path": "a.py", "level": true}'},  # bool must not match int enum.
            16: {"name": "read_file", "arguments": '{"path": "a.py", "note": 123}'},  # Wrong union type.
            # Fix 8 (pass 5): recursive nested object/array/prefixItems/anyOf/oneOf validation.
            17: {"name": "read_file", "arguments": '{"path": "a.py", "edits": [{}]}'},  # Missing nested required path.
            18: {"name": "read_file", "arguments": '{"path": "a.py", "edits": [{"path": 42}]}'},  # Nested wrong type.
            19: {"name": "read_file", "arguments": '{"path": "a.py", "cfg": {"host": "x"}}'},  # Missing nested port.
            20: {"name": "read_file", "arguments": '{"path": "a.py", "pair": ["k", "bad"]}'},  # Wrong prefixItems type.
            21: {"name": "read_file", "arguments": '{"path": "a.py", "pair": ["k", 1, "extra"]}'},  # Disallowed extra item.
            22: {"name": "read_file", "arguments": '{"path": "a.py", "target": 99}'},  # Fails anyOf.
            23: {"name": "read_file", "arguments": '{"path": "a.py", "one": true}'},  # Fails oneOf.
            # Fix 6 (pass 6): additionalProperties False and typed schema dict.
            24: {"name": "read_file", "arguments": '{"path": "a.py", "strict_obj": {"a": "ok", "extra": 1}}'},
            25: {"name": "read_file", "arguments": '{"path": "a.py", "typed_map": {"name": "m", "bad": "str"}}'},
            26: {"name": "read_file", "arguments": '{"path": "a.py", "typed_map": {"name": "m", "bad": true}}'},
            # Fix 8 (pass 7): JSON Schema value constraints.
            27: {"name": "read_file", "arguments": '{"path": "a.py", "version": 3}'},  # const
            28: {"name": "read_file", "arguments": '{"path": "a.py", "bounded": 0}'},  # minimum
            29: {"name": "read_file", "arguments": '{"path": "a.py", "bounded": 11}'},  # maximum
            30: {"name": "read_file", "arguments": '{"path": "a.py", "exclusive": 0.0}'},  # exclusiveMinimum
            31: {"name": "read_file", "arguments": '{"path": "a.py", "exclusive": 1.0}'},  # exclusiveMaximum
            32: {"name": "read_file", "arguments": '{"path": "a.py", "exclusive": 0.25}'},  # multipleOf
            33: {"name": "read_file", "arguments": '{"path": "a.py", "slug": "a"}'},  # minLength
            34: {"name": "read_file", "arguments": '{"path": "a.py", "slug": "toolong"}'},  # maxLength
            35: {"name": "read_file", "arguments": '{"path": "a.py", "slug": "ab12"}'},  # pattern
            36: {"name": "read_file", "arguments": '{"path": "a.py", "uniq": []}'},  # minItems
            37: {"name": "read_file", "arguments": '{"path": "a.py", "uniq": [1, 2, 3, 4]}'},  # maxItems
            38: {"name": "read_file", "arguments": '{"path": "a.py", "uniq": [1, 1.0]}'},  # uniqueItems
            39: {"name": "read_file", "arguments": '{"path": "a.py", "typed_map": {}}'},  # minProperties
            40: {"name": "read_file", "arguments": '{"path": "a.py", "typed_map": {"name": "m", "a": 1, "b": 2}}'},  # maxProperties
            # Fix 7 (pass 8): local $ref (#/$defs, #/definitions, recursive tree) + cycle + broken/external fail-closed.
            41: {"name": "ref_tool", "arguments": json.dumps({"port": 8080, "tag": "v1", "tree": {"id": 1, "child": {"id": 2}}})},
            42: {"name": "ref_tool", "arguments": '{"port": 70000}'},  # violates #/$defs/Port maximum
            43: {"name": "ref_tool", "arguments": '{"tag": "x"}'},  # violates #/definitions/Tag minLength
            44: {"name": "ref_tool", "arguments": '{"tree": {"id": 1, "child": {"id": "bad"}}}'},  # invalid recursive child
            45: {"name": "ref_tool", "arguments": '{"cyclic": 1}'},  # cycle fails closed without RecursionError
            46: {"name": "ref_tool", "arguments": '{"broken": 1}'},  # unresolved local $ref fails closed
            47: {"name": "ref_tool", "arguments": '{"external": 1}'},  # external $ref fails closed
        }, tools)
        self.assertEqual(valid, 3)
        self.assertEqual(invalid, 45)

    def test_sse_error_and_truncated_stream_detection(self):
        mode = {"kind": "error"}

        def handle(handler, method, path, body):
            handler.send_response(200)
            handler.end_headers()
            partial = {"choices": [{"delta": {"content": "partial", "tool_calls": [
                {"index": 0, "function": {"name": "read_file", "arguments": '{"path":"a"}'}}
            ]}}]}
            handler.wfile.write(b"data: " + json.dumps(partial).encode() + b"\n\n")
            if mode["kind"] == "error":
                handler.wfile.write(b"data: " + json.dumps({"error": {"message": "context full"}}).encode() + b"\n\n")
            # For truncated mode, close stream without [DONE] or finish_reason.

        with MockServer(handle) as srv:
            sessions = [{"task_id": "t0", "tools": cc_turns_bench.SYNTHETIC_TOOLS, "cuts": [
                [{"role": "user", "content": "turn0"}],
                [{"role": "user", "content": "turn0"}, {"role": "assistant", "content": "a0"}, {"role": "user", "content": "turn1"}],
            ]}]
            summ_err, rows_err = cc_turns_bench.run_level(srv.url, "m", sessions, 1, 2, 16, 0.0, 42)
            self.assertEqual(len(rows_err), 1)  # Stopped after failed turn 0.
            self.assertFalse(rows_err[0]["completed"])
            self.assertIn("context full", rows_err[0]["error"])
            self.assertFalse(rows_err[0]["non_empty"])
            self.assertEqual(summ_err["completed_turns"], 0)
            self.assertEqual(summ_err["error_turns"], 1)
            self.assertEqual(summ_err["valid_tool_calls"], 0)

            mode["kind"] = "truncated"
            summ_trunc, rows_trunc = cc_turns_bench.run_level(srv.url, "m", sessions, 1, 2, 16, 0.0, 42)
            self.assertFalse(rows_trunc[0]["completed"])
            self.assertIn("truncated stream", rows_trunc[0]["error"])
            self.assertFalse(rows_trunc[0]["non_empty"])
            self.assertEqual(summ_trunc["completed_turns"], 0)
            self.assertEqual(summ_trunc["error_turns"], 1)

        # Fix 7 (pass 5) + Fix 3 (pass 6): non-object SSE payloads and malformed nested delta/tool_calls fields
        # record structured malformed SSE payload errors instead of raising AttributeError/TypeError.
        bad_payloads = (
            b"[]",
            b'"hello"',
            json.dumps({"choices": [{"delta": {"content": 123}}]}).encode(),
            json.dumps({"choices": [{"delta": {"reasoning_content": ["x"]}}]}).encode(),
            json.dumps({"choices": [{"delta": {"tool_calls": [123]}}]}).encode(),
            json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": "bad"}]}}]}).encode(),
            json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": 42}}]}}]}).encode(),
        )
        for bad_payload in bad_payloads:
            def handle_bad_sse(handler, method, path, body, payload=bad_payload):
                handler.send_response(200)
                handler.end_headers()
                handler.wfile.write(b"data: " + payload + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")

            with MockServer(handle_bad_sse) as srv:
                r = cc_turns_bench.send_turn(srv.url, "m", [{"role": "user", "content": "hi"}], [], 8, 42)
                self.assertFalse(r["completed"])
                self.assertIn("malformed SSE payload", r["error"])

        # Fix 7 (pass 7) + Fix 5 & 6 (pass 8): malformed/non-ASCII numeric accounting and cached_tokens > prompt_tokens.
        self.assertIsNone(cc_turns_bench._parse_int_field("\u00b2"))
        self.assertIsNone(cc_turns_bench._parse_int_field("+\u00b2"))
        self.assertIsNone(cc_turns_bench._parse_float_field("\u00b2"))
        bad_acct_events = (
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"completion_tokens": "unknown"}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"completion_tokens": "\u00b2"}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "timings": {"predicted_n": True}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "timings": {"predicted_n": 3.5}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "timings": {"predicted_n": 4, "prompt_n": "bad", "cache_n": 0}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "timings": {"predicted_n": 4, "prompt_n": "\u00b2", "cache_n": 0}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "timings": {"predicted_n": 4, "prompt_n": 10, "cache_n": False}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 120}, "completion_tokens": 4}},
        )
        for bad_ev in bad_acct_events:
            def handle_bad_acct(handler, method, path, body, ev=bad_ev):
                handler.send_response(200)
                handler.end_headers()
                handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")

            with MockServer(handle_bad_acct) as srv:
                r = cc_turns_bench.send_turn(srv.url, "m", [{"role": "user", "content": "hi"}], [], 8, 42)
                self.assertFalse(r["completed"])
                self.assertIn("invalid token accounting", r["error"])

        # Fix 6 (pass 5) + Fix 2 (pass 6) + Fix 6 (pass 8): OpenAI usage fallback keeps unsplit prompt_tokens in
        # prompt_tokens_total without crediting it as fresh prompt_n, and rejects cached_tokens > prompt_tokens.
        self.assertEqual(
            cc_turns_bench.extract_prompt_cache_counts({}, {"prompt_tokens": 1020, "prompt_tokens_details": {"cached_tokens": 1000}}),
            (20, 1000, 1020),
        )
        self.assertEqual(
            cc_turns_bench.extract_prompt_cache_counts({}, {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 120}}),
            (None, None, None),
        )
        self.assertEqual(cc_turns_bench.extract_prompt_cache_counts({}, {"prompt_tokens": 500}), (None, None, 500))
        self.assertEqual(cc_turns_bench.extract_prompt_cache_counts({}, {"completion_tokens": 16}), (None, None, None))

        def handle_usage_only_no_prompt(handler, method, path, body):
            handler.send_response(200)
            handler.end_headers()
            ev = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                  "usage": {"completion_tokens": 4}}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_usage_only_no_prompt) as srv:
            summ, rows = cc_turns_bench.run_level(srv.url, "m", [sessions[0]], 1, 1, 8, 0.0, 42)
            self.assertEqual(summ["completed_turns"], 1)
            self.assertIsNone(rows[0]["prompt_n"])
            self.assertIsNone(rows[0]["cache_n"])
            self.assertIsNone(summ["total_prompt_tokens"])
            self.assertIsNone(summ["total_cached_tokens"])

    def test_sweep_kernels_workload_invocation_without_sessions_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = str(Path(tmp) / "wl.json")
            warm = cc_turns_bench.parse_args(["--url", "http://127.0.0.1:8080", "--workload", "warm23", "--out", out_path])
            self.assertEqual(warm.level_list, [23])
            self.assertFalse(warm.ignore_eos)
            self.assertTrue(warm.warmup)
            cold23 = cc_turns_bench.parse_args(["--url", "http://127.0.0.1:8080", "--workload", "c23", "--out", out_path])
            self.assertEqual(cold23.level_list, [23])
            self.assertFalse(cold23.warmup)
            fixed = cc_turns_bench.parse_args(["--url", "http://127.0.0.1:8080", "--workload", "c8-fixed", "--out", out_path])
            self.assertEqual(fixed.level_list, [8])
            self.assertTrue(fixed.ignore_eos)
            self.assertFalse(fixed.warmup)

            def handle(handler, method, path, body):
                handler.send_response(200)
                handler.end_headers()
                req_max = int(body.get("max_tokens", 4))
                toks = ("a", "b", "c", "d")[:req_max]
                for tok in toks:
                    time.sleep(0.001)
                    ev = {"choices": [{"delta": {"content": tok}}]}
                    handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                    handler.wfile.flush()
                done = {"choices": [{"delta": {}, "finish_reason": "length"}],
                        "timings": {"prompt_n": 20, "cache_n": 0, "predicted_n": len(toks), "predicted_ms": 10.0}}
                handler.wfile.write(b"data: " + json.dumps(done).encode() + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")

            with MockServer(handle) as srv:
                with mock.patch.dict(os.environ, {"CC_SESSIONS_FILE": ""}, clear=False):
                    rc = cc_turns_bench.main(["--url", srv.url, "--workload", "c1-fixed", "--turns", "2",
                                              "--max-tokens", "4", "--out", out_path])
                self.assertEqual(rc, 0)
                report = json.loads(Path(out_path).read_text())
                self.assertEqual(report["workload"], "c1-fixed")
                self.assertEqual(report["session_source"], "synthetic")
                self.assertEqual(report["workload_effective"], "c1-fixed:synthetic")
                self.assertFalse(report["warmup"])
                self.assertEqual(report["levels"][0]["summary"]["completed_turns"], 2)
                self.assertEqual(report["levels"][0]["summary"]["warmup_completed"], 0)
                self.assertEqual(len(srv.requests), 2)
                self.assertTrue(srv.requests[0][2]["ignore_eos"])

            # Fix 1, 2, 3 (pass 5): warm23 primes sessions outside the timed window (allowing empty 1-token
            # EOS primes), observes real Turn 0 cache hits, and exposes projected_later_turn_tok_s cleanly.
            primed_prompts = set()
            warm_eos_count = {"n": 0}

            def handle_warm_cached(handler, method, path, body):
                handler.send_response(200)
                handler.end_headers()
                key = json.dumps(body.get("messages", []), sort_keys=True)
                was_primed = key in primed_prompts
                if body.get("cache_prompt", True):
                    primed_prompts.add(key)
                req_max = int(body.get("max_tokens", 4))
                if req_max == 1:
                    # Simulate immediate EOS/control token on 1-token warmup prime (0 or 1 predicted_n, empty delta).
                    warm_eos_count["n"] += 1
                    pred_n = 0 if warm_eos_count["n"] == 1 else 1
                    done = {"choices": [{"delta": {}, "finish_reason": "stop"}],
                            "timings": {"prompt_n": 20, "cache_n": 0, "predicted_n": pred_n, "predicted_ms": 0.0,
                                        "predicted_per_second": 0.0}}
                    handler.wfile.write(b"data: " + json.dumps(done).encode() + b"\n\n")
                    handler.wfile.write(b"data: [DONE]\n\n")
                    return
                toks = ("a", "b", "c", "d")[:req_max]
                for tok in toks:
                    time.sleep(0.001)
                    ev = {"choices": [{"delta": {"content": tok}}]}
                    handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                    handler.wfile.flush()
                done = {"choices": [{"delta": {}, "finish_reason": "length"}],
                        "timings": {"prompt_n": 1 if was_primed else 20, "cache_n": 19 if was_primed else 0,
                                    "predicted_n": len(toks), "predicted_ms": 10.0}}
                handler.wfile.write(b"data: " + json.dumps(done).encode() + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")

            with MockServer(handle_warm_cached) as srv:
                with mock.patch.dict(os.environ, {"CC_SESSIONS_FILE": ""}, clear=False):
                    rc = cc_turns_bench.main(["--url", srv.url, "--workload", "warm23", "--levels", "2",
                                              "--turns", "2", "--max-tokens", "4", "--out", out_path])
                self.assertEqual(rc, 0)
                report = json.loads(Path(out_path).read_text())
                summ = report["levels"][0]["summary"]
                self.assertTrue(report["warmup"])
                self.assertTrue(summ["warmup"])
                self.assertEqual(summ["warmup_completed"], 2)
                self.assertEqual(summ["warmup_errors"], [])
                self.assertEqual(summ["turn0_cached_tokens"], 38)
                self.assertEqual(summ["total_turns"], 4)
                self.assertEqual(summ["completed_turns"], 4)
                self.assertIn("projected_later_turn_tok_s", summ)
                self.assertNotIn("later_turn_aggregate_tok_s", summ)
                self.assertAlmostEqual(summ["projected_later_turn_tok_s"], 600.0, places=2)
                # 2 warmup calls (max_tokens=1, cache_prompt=True) precede the 4 timed calls (max_tokens=4).
                self.assertEqual(len(srv.requests), 6)
                self.assertEqual([r[2]["max_tokens"] for r in srv.requests[:2]], [1, 1])
                self.assertTrue(all(r[2]["cache_prompt"] for r in srv.requests[:2]))
                self.assertEqual([r[2]["max_tokens"] for r in srv.requests[2:]], [4, 4, 4, 4])

            # Negative test (Fix 3 pass 5 + Fix 1 pass 6): warm23 must require EVERY Turn 0 session to report
            # cache_n > 0; partial warm (1 warm + 1 cold) AND missing cache_n (None) must BOTH fail exit 1.
            with MockServer(handle) as srv:
                with mock.patch.dict(os.environ, {"CC_SESSIONS_FILE": ""}, clear=False):
                    rc = cc_turns_bench.main(["--url", srv.url, "--workload", "warm23", "--levels", "2",
                                              "--turns", "1", "--max-tokens", "4", "--out", out_path])
                self.assertEqual(rc, 1)
                report = json.loads(Path(out_path).read_text())
                summ = report["levels"][0]["summary"]
                self.assertEqual(summ["turn0_cached_tokens"], 0)
                self.assertEqual(len(summ["warmup_errors"]), 2)
                self.assertTrue(all("warmup_cache_miss" in e["error"] for e in summ["warmup_errors"]))

            # Partial warm (session 0 cached, session 1 cold) must fail with per-session warmup_cache_miss.
            def handle_partial_warm(handler, method, path, body):
                handler.send_response(200)
                handler.end_headers()
                sys_txt = body["messages"][0]["content"]
                req_max = int(body.get("max_tokens", 4))
                is_sess0 = "synth-000" in sys_txt
                ev = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                      "timings": {"prompt_n": 1 if (req_max > 1 and is_sess0) else 20,
                                  "cache_n": 19 if (req_max > 1 and is_sess0) else 0,
                                  "predicted_n": 1 if req_max == 1 else 4, "predicted_ms": 10.0}}
                handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")

            with MockServer(handle_partial_warm) as srv:
                with mock.patch.dict(os.environ, {"CC_SESSIONS_FILE": ""}, clear=False):
                    rc = cc_turns_bench.main(["--url", srv.url, "--workload", "warm23", "--levels", "2",
                                              "--turns", "1", "--max-tokens", "4", "--out", out_path])
                self.assertEqual(rc, 1)
                report = json.loads(Path(out_path).read_text())
                werrs = report["levels"][0]["summary"]["warmup_errors"]
                self.assertEqual(len(werrs), 1)
                self.assertEqual(werrs[0]["session_idx"], 1)
                self.assertIn("warmup_cache_miss", werrs[0]["error"])

            # Missing cache_n (usage-only without cached_tokens) on warm23 must ALSO fail exit 1.
            def handle_no_cache_stats(handler, method, path, body):
                handler.send_response(200)
                handler.end_headers()
                ev = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 20, "completion_tokens": 1}}
                handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")

            with MockServer(handle_no_cache_stats) as srv:
                with mock.patch.dict(os.environ, {"CC_SESSIONS_FILE": ""}, clear=False):
                    rc = cc_turns_bench.main(["--url", srv.url, "--workload", "warm23", "--levels", "1",
                                              "--turns", "1", "--max-tokens", "4", "--out", out_path])
                self.assertEqual(rc, 1)
                report = json.loads(Path(out_path).read_text())
                werrs = report["levels"][0]["summary"]["warmup_errors"]
                self.assertEqual(len(werrs), 1)
                self.assertIn("cache_n=None", werrs[0]["error"])

            # Fix 6 (pass 7): tiny 10% tool-only cache hit (10/100 tokens) must NOT pass warm23.
            def handle_tiny_tool_cache(handler, method, path, body):
                handler.send_response(200)
                handler.end_headers()
                req_max = int(body.get("max_tokens", 4))
                ev = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                      "timings": {"prompt_n": 100 if req_max == 1 else 90,
                                  "cache_n": 0 if req_max == 1 else 10,
                                  "predicted_n": 1 if req_max == 1 else 4, "predicted_ms": 10.0}}
                handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")

            with MockServer(handle_tiny_tool_cache) as srv:
                with mock.patch.dict(os.environ, {"CC_SESSIONS_FILE": ""}, clear=False):
                    rc = cc_turns_bench.main(["--url", srv.url, "--workload", "warm23", "--levels", "1",
                                              "--turns", "1", "--max-tokens", "4", "--out", out_path])
                self.assertEqual(rc, 1)
                report = json.loads(Path(out_path).read_text())
                werrs = report["levels"][0]["summary"]["warmup_errors"]
                self.assertEqual(len(werrs), 1)
                self.assertIn("warmup_cache_miss", werrs[0]["error"])
                self.assertIn("10/100", werrs[0]["error"])

            # Fix 1 (pass 8): 9000 shared prefix cached + 1000 private history evicted must STILL fail warm23.
            def handle_private_evicted(handler, method, path, body):
                handler.send_response(200)
                handler.end_headers()
                req_max = int(body.get("max_tokens", 4))
                ev = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                      "timings": {"prompt_n": 10000 if req_max == 1 else 1000,
                                  "cache_n": 0 if req_max == 1 else 9000,
                                  "predicted_n": 1 if req_max == 1 else 4, "predicted_ms": 10.0}}
                handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")

            with MockServer(handle_private_evicted) as srv:
                with mock.patch.dict(os.environ, {"CC_SESSIONS_FILE": ""}, clear=False):
                    rc = cc_turns_bench.main(["--url", srv.url, "--workload", "warm23", "--levels", "1",
                                              "--turns", "1", "--max-tokens", "4", "--out", out_path])
                self.assertEqual(rc, 1)
                report = json.loads(Path(out_path).read_text())
                werrs = report["levels"][0]["summary"]["warmup_errors"]
                self.assertEqual(len(werrs), 1)
                self.assertIn("warmup_cache_miss", werrs[0]["error"])
                self.assertIn("9000/10000", werrs[0]["error"])

            # Fix 5 (pass 6 + pass 7): multi-level --levels 1,2 isolates BOTH system prompt AND tool declarations.
            orig_tool0_desc = cc_turns_bench.SYNTHETIC_TOOLS[0]["function"]["description"]
            with MockServer(handle) as srv:
                with mock.patch.dict(os.environ, {"CC_SESSIONS_FILE": ""}, clear=False):
                    rc = cc_turns_bench.main(["--url", srv.url, "--workload", "c1-fixed", "--levels", "1,2",
                                              "--turns", "1", "--max-tokens", "4", "--out", out_path])
                self.assertEqual(rc, 0)
                report = json.loads(Path(out_path).read_text())
                tag0 = report["levels"][0]["summary"]["level_tag"]
                tag1 = report["levels"][1]["summary"]["level_tag"]
                self.assertNotEqual(tag0, tag1)
                self.assertIn(report["run_id"], tag0)
                self.assertIn(report["run_id"], tag1)
                lvl1_sys = srv.requests[0][2]["messages"][0]["content"]
                lvl2_sys_a = srv.requests[1][2]["messages"][0]["content"]
                lvl2_sys_b = srv.requests[2][2]["messages"][0]["content"]
                self.assertTrue(lvl1_sys.startswith(f"[bench {tag0}]"))
                self.assertTrue(lvl2_sys_a.startswith(f"[bench {tag1}]"))
                self.assertTrue(lvl2_sys_b.startswith(f"[bench {tag1}]"))
                # First tool's description (rendered before system by Inkling's Jinja template) is also tagged.
                lvl1_tool_desc = srv.requests[0][2]["tools"][0]["function"]["description"]
                lvl2_tool_desc_a = srv.requests[1][2]["tools"][0]["function"]["description"]
                lvl2_tool_desc_b = srv.requests[2][2]["tools"][0]["function"]["description"]
                self.assertTrue(lvl1_tool_desc.startswith(f"[bench {tag0}]"))
                self.assertTrue(lvl2_tool_desc_a.startswith(f"[bench {tag1}]"))
                self.assertEqual(lvl2_tool_desc_a, lvl2_tool_desc_b)
                self.assertNotEqual(lvl1_tool_desc, lvl2_tool_desc_a)
                # Original SYNTHETIC_TOOLS must not be mutated.
                self.assertEqual(cc_turns_bench.SYNTHETIC_TOOLS[0]["function"]["description"], orig_tool0_desc)

            # Fix 7 (pass 6) + Fix 1, 2, 3, 4 (pass 7): sweep_kernels macro command builder, --tuned env passing,
            # --prompt-chunk forwarding, port-in-use preflight, early process exit, and non-zero failure exit code.
            engine_dir = Path(tmp) / "engine"
            engine_dir.mkdir()
            fake_srv = engine_dir / "llama-server"
            fake_srv.write_text("#!/bin/sh\n", encoding="utf-8")
            macro_dir = Path(tmp) / "macro"
            macro_dir.mkdir()
            sw_args = sweep_kernels.parse_args([
                "--mode", "macro", "--engine-dir", str(engine_dir),
                "--out", str(macro_dir), "--presets", str(Path(tmp) / "p.json"),
                "--profile", "tensor-4",
            ])
            self.assertEqual(sw_args.bench_script, "scripts/inkling2/cc_turns_bench.py")
            macro_trials = sweep_kernels.build_macro_trials(
                [{"name": "base", "env": {}}, {"name": "top1", "env": {"FOO": "1"}}],
                max_presets=2, ar_blocks=["4", "16"], ar_chunks=["65536"],
                prompt_steps=["512"], prompt_chunks=["64", "256"], draft_depths=["3"],
            )
            env_by_trial = {}
            chunk_by_trial = {}
            for trial in macro_trials:
                tuned_tmp = sweep_kernels.write_trial_tuned_file(macro_dir, trial["name"], "tensor-4", trial["env"])
                try:
                    serve_cmd, bench_cmds = sweep_kernels.build_macro_commands(
                        sw_args, trial, ["warm23", "c8-fixed"], macro_dir, tuned_path=tuned_tmp
                    )
                    self.assertNotIn("--engine-dir", serve_cmd)
                    self.assertIn("--server", serve_cmd)
                    self.assertEqual(serve_cmd[serve_cmd.index("--server") + 1], str(fake_srv))
                    parsed_serve = serve.arguments(serve_cmd[2:])
                    self.assertEqual(parsed_serve.server, fake_srv)
                    plan_argv, plan_env = serve.make_plan(parsed_serve)
                    env_by_trial[trial["name"]] = plan_env
                    chunk_by_trial[trial["name"]] = plan_argv[plan_argv.index("--prompt-chunk") + 1]
                    for wl, bcmd, _ in bench_cmds:
                        self.assertEqual(bcmd[1], "scripts/inkling2/cc_turns_bench.py")
                        parsed_bench = cc_turns_bench.parse_args(bcmd[2:])
                        self.assertEqual(parsed_bench.workload, wl)
                finally:
                    tuned_tmp.unlink(missing_ok=True)
            # Fix 1: per-trial --tuned JSON delivers GGML_CUDA_AR_GATHER_BLOCKS=4 vs 16 through serve.make_plan().
            self.assertEqual(env_by_trial["ar_gather_4"]["GGML_CUDA_AR_GATHER_BLOCKS"], "4")
            self.assertEqual(env_by_trial["ar_gather_16"]["GGML_CUDA_AR_GATHER_BLOCKS"], "16")
            # Fix 4: --prompt-chunks actually sweeps --prompt-chunk 64 vs 256 (default remains 128).
            self.assertEqual(chunk_by_trial["preset_base"], "128")
            self.assertEqual(chunk_by_trial["prompt_chunk_64"], "64")
            self.assertEqual(chunk_by_trial["prompt_chunk_256"], "256")
            with self.assertRaises(ValueError):
                serve.make_plan(serve.arguments(["--profile", "tensor-4", "--prompt-chunk", "0", "--tuned", os.devnull]))

            # Fix 2 (pass 8): --extra-serve-args with --tuned <path> or --tuned=<path> merges base tuned JSON
            # with trial overrides taking precedence and strips duplicate --tuned flags.
            base_tuned = Path(tmp) / "base_tuned.json"
            base_tuned.write_text(json.dumps({
                "tensor-4": {
                    "--keep-graphs": 48,
                    "GGML_CUDA_AR_GATHER_BLOCKS": "8",
                    "GGML_CUDA_MMQ_FIXUP_WARPS": "4",
                }
            }), encoding="utf-8")
            for extra_arg in (f"--tuned {base_tuned}", f"--tuned={base_tuned}"):
                sw_merge = sweep_kernels.parse_args([
                    "--mode", "macro", "--engine-dir", str(engine_dir),
                    "--out", str(macro_dir), "--presets", str(Path(tmp) / "p.json"),
                    "--profile", "tensor-4", f"--extra-serve-args={extra_arg}",
                ])
                extracted, _ = sweep_kernels.extract_tuned_from_extra_args(sw_merge.extra_serve_args.split())
                self.assertEqual(extracted, base_tuned)
                merged_path = sweep_kernels.write_trial_tuned_file(
                    macro_dir, "merge_test", "tensor-4", {"GGML_CUDA_AR_GATHER_BLOCKS": "16"},
                    base_tuned_path=extracted,
                )
                try:
                    merged_cmd, _ = sweep_kernels.build_macro_commands(
                        sw_merge, {"name": "merge_test", "env": {"GGML_CUDA_AR_GATHER_BLOCKS": "16"}, "serve_extra": []},
                        ["warm23"], macro_dir, tuned_path=merged_path,
                    )
                    self.assertEqual(merged_cmd.count("--tuned"), 1)
                    self.assertFalse(any(tok.startswith("--tuned=") for tok in merged_cmd))
                    _, merged_env = serve.make_plan(serve.arguments(merged_cmd[2:]))
                    self.assertEqual(merged_env["GGML_CUDA_AR_GATHER_BLOCKS"], "16")
                    self.assertEqual(merged_env["GGML_CUDA_MMQ_FIXUP_WARPS"], "4")
                    # 64 is the engine's own count, which the plan leaves unwritten
                    self.assertEqual(merged_env["LLAMA_GRAPH_SLOTS"], "48")
                finally:
                    merged_path.unlink(missing_ok=True)

            # Fix 2 & 3: port-in-use preflight fails fast with exit 1 without launching candidate server.
            presets_json = Path(tmp) / "presets.json"
            presets_json.write_text(json.dumps([{"name": "p0", "env": {"GGML_CUDA_AR_GATHER_BLOCKS": "4"}}]), encoding="utf-8")
            marker = Path(tmp) / "launched.txt"
            exit_srv = Path(tmp) / "exit_srv.py"
            exit_srv.write_text(
                f"import pathlib, sys\npathlib.Path({str(marker)!r}).write_text('ran')\nsys.exit(42)\n",
                encoding="utf-8",
            )
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
                occupied.bind(("127.0.0.1", 0))
                occupied.listen(1)
                busy_port = occupied.getsockname()[1]
                busy_out = Path(tmp) / "macro_busy"
                rc_busy = sweep_kernels.run_macro(sweep_kernels.parse_args([
                    "--mode", "macro", "--engine-dir", str(engine_dir), "--out", str(busy_out),
                    "--presets", str(presets_json), "--serve-script", str(exit_srv),
                    "--port", str(busy_port), "--ar-gather-blocks", "", "--ar-chunk-bytes", "",
                    "--prompt-steps", "", "--prompt-chunks", "", "--draft-depths", "",
                ]))
            self.assertEqual(rc_busy, 1)
            self.assertFalse(marker.exists())
            busy_rec = json.loads((busy_out / "macro-results.jsonl").read_text().splitlines()[0])
            self.assertFalse(busy_rec["ok"])
            self.assertIn("already in use", busy_rec["workloads"]["error"])

            # Fix 2 & 3: candidate server exiting immediately fails readiness immediately with exit code 1.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free_sock:
                free_sock.bind(("127.0.0.1", 0))
                free_port = free_sock.getsockname()[1]
            t_early = time.monotonic()
            early_out = Path(tmp) / "macro_early"
            rc_early = sweep_kernels.run_macro(sweep_kernels.parse_args([
                "--mode", "macro", "--engine-dir", str(engine_dir), "--out", str(early_out),
                "--presets", str(presets_json), "--serve-script", str(exit_srv),
                "--port", str(free_port), "--server-timeout", "30",
                "--ar-gather-blocks", "", "--ar-chunk-bytes", "",
                "--prompt-steps", "", "--prompt-chunks", "", "--draft-depths", "",
            ]))
            self.assertLess(time.monotonic() - t_early, 5.0)
            self.assertEqual(rc_early, 1)
            self.assertTrue(marker.exists())
            early_rec = json.loads((early_out / "macro-results.jsonl").read_text().splitlines()[0])
            self.assertFalse(early_rec["ok"])
            self.assertIn("exited early with code 42", early_rec["workloads"]["error"])
            # Temp --tuned JSON cleaned up after trial.
            self.assertEqual(list(early_out.glob(".*_tuned_*.json")), [])

            # Fix 3: healthy server + failing workload must return exit code 1.
            healthy_srv = Path(tmp) / "healthy_srv.py"
            healthy_srv.write_text(
                "import http.server, sys\n"
                "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
                "class H(http.server.BaseHTTPRequestHandler):\n"
                "    def log_message(self, *_): pass\n"
                "    def do_GET(self): self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n"
                "http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()\n",
                encoding="utf-8",
            )
            fail_bench = Path(tmp) / "fail_bench.py"
            fail_bench.write_text("import sys; sys.exit(1)\n", encoding="utf-8")
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free_sock2:
                free_sock2.bind(("127.0.0.1", 0))
                free_port2 = free_sock2.getsockname()[1]
            wl_fail_out = Path(tmp) / "macro_wl_fail"
            rc_wl_fail = sweep_kernels.run_macro(sweep_kernels.parse_args([
                "--mode", "macro", "--engine-dir", str(engine_dir), "--out", str(wl_fail_out),
                "--presets", str(presets_json), "--serve-script", str(healthy_srv),
                "--bench-script", str(fail_bench), "--workloads", "warm23",
                "--port", str(free_port2), "--server-timeout", "10",
                "--ar-gather-blocks", "", "--ar-chunk-bytes", "",
                "--prompt-steps", "", "--prompt-chunks", "", "--draft-depths", "",
            ]))
            self.assertEqual(rc_wl_fail, 1)
            wl_rec = json.loads((wl_fail_out / "macro-results.jsonl").read_text().splitlines()[0])
            self.assertFalse(wl_rec["ok"])
            self.assertEqual(wl_rec["workloads"]["warm23"]["rc"], 1)

            # Fix 3 (pass 8) + Fix 4 (pass 9): rc=0 with missing, empty {}, malformed JSON, or invalid UTF-8
            # must fail exit 1; rc=0 with non-empty JSON dict must succeed exit 0.
            for case_name, script_body, expect_rc, expect_err in (
                ("missing", "import sys; sys.exit(0)\n", 1, "missing workload report"),
                ("empty_obj",
                 "import pathlib, sys\np = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\np.write_text('{}')\n",
                 1, "empty or non-object"),
                ("malformed",
                 "import pathlib, sys\np = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\np.write_text('{bad')\n",
                 1, "malformed workload report"),
                ("invalid_utf8",
                 "import pathlib, sys\np = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\np.write_bytes(b'\\xff\\xfe\\x00')\n",
                 1, "malformed workload report"),
                ("valid",
                 "import json, pathlib, sys\np = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\np.write_text(json.dumps({'levels': [{'ok': True}]}))\n",
                 0, None),
            ):
                bscript = Path(tmp) / f"bench_{case_name}.py"
                bscript.write_text(script_body, encoding="utf-8")
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_port:
                    s_port.bind(("127.0.0.1", 0))
                    c_port = s_port.getsockname()[1]
                c_out = Path(tmp) / f"macro_{case_name}"
                rc_case = sweep_kernels.run_macro(sweep_kernels.parse_args([
                    "--mode", "macro", "--engine-dir", str(engine_dir), "--out", str(c_out),
                    "--presets", str(presets_json), "--serve-script", str(healthy_srv),
                    "--bench-script", str(bscript), "--workloads", "warm23",
                    "--port", str(c_port), "--server-timeout", "10",
                    "--ar-gather-blocks", "", "--ar-chunk-bytes", "",
                    "--prompt-steps", "", "--prompt-chunks", "", "--draft-depths", "",
                ]))
                self.assertEqual(rc_case, expect_rc)
                c_rec = json.loads((c_out / "macro-results.jsonl").read_text().splitlines()[0])
                self.assertEqual(c_rec["ok"], expect_rc == 0)
                if expect_err is not None:
                    self.assertIn(expect_err, c_rec["workloads"]["warm23"]["error"])
                else:
                    self.assertNotIn("error", c_rec["workloads"]["warm23"])

            # Fix 3 (pass 9): when --extra-serve-args omits --tuned, seed from sibling tuned.json (serve.TUNED);
            # when --extra-serve-args passes --tuned=/dev/null, do NOT inherit sibling tuned.json.
            tuned_srv_dir = Path(tmp) / "srv_with_tuned"
            tuned_srv_dir.mkdir()
            (tuned_srv_dir / "tuned.json").write_text(json.dumps({
                "tensor-4": {
                    "--keep-graphs": 64,
                    "GGML_CUDA_MMQ_FIXUP_WARPS": "4",
                    "GGML_CUDA_AR_GATHER_BLOCKS": "8",
                }
            }), encoding="utf-8")
            captured_tuned = Path(tmp) / "captured_tuned.json"
            capture_srv = tuned_srv_dir / "serve.py"
            capture_srv.write_text(
                "import http.server, pathlib, sys\n"
                "t_path = pathlib.Path(sys.argv[sys.argv.index('--tuned') + 1])\n"
                f"pathlib.Path({str(captured_tuned)!r}).write_text(t_path.read_text(encoding='utf-8'), encoding='utf-8')\n"
                "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
                "class H(http.server.BaseHTTPRequestHandler):\n"
                "    def log_message(self, *_): pass\n"
                "    def do_GET(self): self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n"
                "http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()\n",
                encoding="utf-8",
            )
            valid_bench = Path(tmp) / "bench_valid.py"
            for extra_flags, expect_inherited in (([], True), ([f"--extra-serve-args=--tuned={os.devnull}"], False)):
                captured_tuned.unlink(missing_ok=True)
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_port:
                    s_port.bind(("127.0.0.1", 0))
                    t_port = s_port.getsockname()[1]
                t_out = Path(tmp) / f"macro_tuned_{'default' if expect_inherited else 'devnull'}"
                rc_t = sweep_kernels.run_macro(sweep_kernels.parse_args([
                    "--mode", "macro", "--engine-dir", str(engine_dir), "--out", str(t_out),
                    "--presets", str(presets_json), "--serve-script", str(capture_srv),
                    "--bench-script", str(valid_bench), "--workloads", "warm23",
                    "--port", str(t_port), "--server-timeout", "10",
                    "--ar-gather-blocks", "", "--ar-chunk-bytes", "",
                    "--prompt-steps", "", "--prompt-chunks", "", "--draft-depths", "",
                    *extra_flags,
                ]))
                self.assertEqual(rc_t, 0)
                seen = json.loads(captured_tuned.read_text(encoding="utf-8"))["tensor-4"]
                self.assertEqual(seen["GGML_CUDA_AR_GATHER_BLOCKS"], "4")
                if expect_inherited:
                    self.assertEqual(seen["GGML_CUDA_MMQ_FIXUP_WARPS"], "4")
                    self.assertEqual(seen["--keep-graphs"], 64)
                else:
                    self.assertNotIn("GGML_CUDA_MMQ_FIXUP_WARPS", seen)
                    self.assertNotIn("--keep-graphs", seen)

            # Warmup failure must fail the benchmark with exit code 1.
            def handle_warm_fail(handler, method, path, body):
                if int(body.get("max_tokens", 0)) == 1:
                    handler.send_response(500)
                    handler.end_headers()
                    handler.wfile.write(b"warmup oom")
                    return
                handle(handler, method, path, body)

            with MockServer(handle_warm_fail) as srv:
                with mock.patch.dict(os.environ, {"CC_SESSIONS_FILE": ""}, clear=False):
                    rc = cc_turns_bench.main(["--url", srv.url, "--workload", "warm23", "--levels", "1",
                                              "--turns", "1", "--max-tokens", "4", "--out", out_path])
                self.assertEqual(rc, 1)
                report = json.loads(Path(out_path).read_text())
                self.assertEqual(len(report["levels"][0]["summary"]["warmup_errors"]), 1)

            # Fix 7: explicit CC_SESSIONS_FILE or --sessions-file pointing to missing path must fail loudly.
            missing_path = str(Path(tmp) / "missing.jsonl")
            with mock.patch.dict(os.environ, {"CC_SESSIONS_FILE": missing_path}, clear=False):
                args_env = cc_turns_bench.parse_args(["--url", "http://127.0.0.1:8080", "--workload", "warm23", "--out", out_path])
                with self.assertRaises(SystemExit) as ctx:
                    cc_turns_bench.load_sessions(args_env, 1)
                self.assertIn("CC_SESSIONS_FILE does not exist", str(ctx.exception))
            args_flag = cc_turns_bench.parse_args([
                "--url", "http://127.0.0.1:8080", "--workload", "warm23",
                "--sessions-file", missing_path, "--out", out_path,
            ])
            with self.assertRaises(SystemExit) as ctx:
                cc_turns_bench.load_sessions(args_flag, 1)
            self.assertIn("--sessions-file does not exist", str(ctx.exception))

            # Negative test: short generation on ignore_eos=True / c1-fixed must fail with exit code 1.
            def handle_short(handler, method, path, body):
                handler.send_response(200)
                handler.end_headers()
                ev = {"choices": [{"delta": {"content": "ab"}, "finish_reason": "stop"}],
                      "timings": {"prompt_n": 20, "cache_n": 0, "predicted_n": 2, "predicted_ms": 5.0}}
                handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")

            with MockServer(handle_short) as srv:
                with mock.patch.dict(os.environ, {"CC_SESSIONS_FILE": ""}, clear=False):
                    rc = cc_turns_bench.main(["--url", srv.url, "--workload", "c1-fixed", "--turns", "2",
                                              "--max-tokens", "4", "--out", out_path])
                self.assertEqual(rc, 1)
                report = json.loads(Path(out_path).read_text())
                self.assertEqual(report["levels"][0]["summary"]["completed_turns"], 0)
                self.assertEqual(report["levels"][0]["summary"]["error_turns"], 1)
                self.assertIn("short fixed-length generation", report["levels"][0]["summary"]["errors"][0]["error"])

    def test_incomplete_read_missing_accounting_and_one_token_decode(self):
        # Fix 1 (pass 2): IncompleteRead mid-stream records structured transport error without crashing run_level.
        class BrokenResp:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n'
                raise http.client.IncompleteRead(b"partial")

        sessions = [{"task_id": "t0", "tools": [], "cuts": [[{"role": "user", "content": "hi"}]]}]
        with mock.patch("urllib.request.urlopen", return_value=BrokenResp()):
            summ, rows = cc_turns_bench.run_level("http://fake", "m", sessions, 1, 1, 8, 0.0, 42)
        self.assertEqual(summ["completed_turns"], 0)
        self.assertEqual(summ["error_turns"], 1)
        self.assertIn("IncompleteRead", rows[0]["error"])

        # Fix 6 (pass 3): HTTPError whose .read() raises IncompleteRead is caught cleanly.
        class BrokenHttpErr(urllib.error.HTTPError):
            def read(self, *args, **kwargs):
                raise http.client.IncompleteRead(b"")

        err = BrokenHttpErr("http://fake/v1/chat/completions", 502, "Bad Gateway", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=err):
            r = cc_turns_bench.send_turn("http://fake", "m", [{"role": "user", "content": "hi"}], [], 8, 42)
        self.assertFalse(r["completed"])
        self.assertIn("HTTP 502", r["error"])
        self.assertIn("error body unreadable", r["error"])

        # Fix 2 (pass 2): terminal stream with text but no timings.predicted_n or usage.completion_tokens fails explicitly.
        def handle_no_accounting(handler, method, path, body):
            handler.send_response(200)
            handler.end_headers()
            ev = {"choices": [{"delta": {"content": "hello"}, "finish_reason": "stop"}]}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_no_accounting) as srv:
            r = cc_turns_bench.send_turn(srv.url, "m", [{"role": "user", "content": "hi"}], [], 8, 42)
            self.assertFalse(r["completed"])
            self.assertIn("missing token accounting", r["error"])

        # Fix 3 (pass 3): finish-only event with completion_tokens=1 and zero visible deltas is NOT non_empty or valid.
        def handle_finish_only(handler, method, path, body):
            handler.send_response(200)
            handler.end_headers()
            ev = {"choices": [{"delta": {}, "finish_reason": "stop"}],
                  "usage": {"completion_tokens": 1}}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_finish_only) as srv:
            summ, rows = cc_turns_bench.run_level(srv.url, "m", sessions, 1, 1, 8, 0.0, 42)
            self.assertFalse(rows[0]["non_empty"])
            self.assertFalse(rows[0]["completed"])
            self.assertIn("empty reply", rows[0]["error"])
            self.assertEqual(summ["completed_turns"], 0)
            self.assertEqual(summ["error_turns"], 1)

        # Fix 2 (pass 3): finish_reason=length with predicted_n < max_tokens fails even when ignore_eos=False.
        def handle_short_length(handler, method, path, body):
            handler.send_response(200)
            handler.end_headers()
            ev = {"choices": [{"delta": {"content": "evicted"}, "finish_reason": "length"}],
                  "timings": {"prompt_n": 10, "cache_n": 0, "predicted_n": 4, "predicted_ms": 20.0}}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_short_length) as srv:
            r = cc_turns_bench.send_turn(srv.url, "m", [{"role": "user", "content": "hi"}], [], 16, 42, ignore_eos=False)
            self.assertFalse(r["completed"])
            self.assertIn("short length-terminated generation", r["error"])

        # Fix 1 & 4 (pass 3) + Fix 1 & 2 (pass 4): 0.0 server rate preserved, (pred_n - 1) / pred_ms used,
        # estimated interval labels honest, and untimed streams yield None rather than fabricating 0.0.
        self.assertEqual(cc_turns_bench.server_decode_rate({"predicted_per_second": 0.0, "predicted_ms": 10.0}, 1), (0.0, 0.0))
        self.assertEqual(cc_turns_bench.server_decode_rate({"predicted_per_second": 0.0, "predicted_ms": 10.0}, 16), (0.0, 0.01))
        self.assertEqual(cc_turns_bench.server_decode_rate({"predicted_ms": 200.0}, 16), (75.0, 0.2))
        self.assertEqual(cc_turns_bench.server_decode_rate({"predicted_ms": 5.0}, 1), (0.0, 0.0))
        self.assertEqual(cc_turns_bench.server_decode_rate({}, 1), (None, 0.0))
        self.assertEqual(cc_turns_bench.server_decode_rate({}, 16), (None, 0.0))

        def handle_spec_burst(handler, method, path, body):
            handler.send_response(200)
            handler.end_headers()
            # Two 8-token bursts only 5ms apart on client, while server timings report true 200ms for 15 decode steps.
            handler.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "eight tokens burst1 "}}]}).encode() + b"\n\n")
            handler.wfile.flush()
            time.sleep(0.005)
            done = {"choices": [{"delta": {"content": "eight tokens burst2"}, "finish_reason": "stop"}],
                    "timings": {"prompt_n": 20, "cache_n": 0, "predicted_n": 16, "predicted_ms": 200.0,
                                "predicted_per_second": 75.0}}
            handler.wfile.write(b"data: " + json.dumps(done).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_spec_burst) as srv:
            summ, rows = cc_turns_bench.run_level(srv.url, "m", sessions, 1, 1, 32, 0.0, 42)
            self.assertEqual(summ["completed_turns"], 1)
            self.assertEqual(summ["completed_streams"], 1)
            self.assertEqual(summ["timed_streams"], 1)
            self.assertEqual(summ["total_predicted_n"], 16)
            self.assertEqual(summ["total_decode_tokens"], 15)
            self.assertAlmostEqual(rows[0]["predicted_per_s"], 75.0, places=2)
            self.assertAlmostEqual(summ["estimated_all_turn_decode_tok_s"], 75.0, places=2)
            self.assertEqual(summ["timing_note"], cc_turns_bench.TIMING_ESTIMATE_NOTE)
            self.assertNotIn("all_turn_measured_tok_s", summ)

        # Fix 2 (pass 4): mixed timed + usage-only wave keeps full token counts and reports None for timing rates.
        call_n = {"n": 0}

        def handle_mixed_timings(handler, method, path, body):
            call_n["n"] += 1
            handler.send_response(200)
            handler.end_headers()
            if call_n["n"] == 1:
                ev = {"choices": [{"delta": {"content": "timed reply"}, "finish_reason": "stop"}],
                      "timings": {"prompt_n": 10, "cache_n": 0, "predicted_n": 16, "predicted_ms": 200.0,
                                  "predicted_per_second": 75.0}}
            else:
                ev = {"choices": [{"delta": {"content": "usage only reply"}, "finish_reason": "stop"}],
                      "usage": {"completion_tokens": 16}}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        two_sessions = [
            {"task_id": "t0", "tools": [], "cuts": [[{"role": "user", "content": "hi 0"}]]},
            {"task_id": "t1", "tools": [], "cuts": [[{"role": "user", "content": "hi 1"}]]},
        ]
        with MockServer(handle_mixed_timings) as srv:
            summ, _ = cc_turns_bench.run_level(srv.url, "m", two_sessions, 2, 1, 32, 0.0, 42)
            self.assertEqual(summ["completed_streams"], 2)
            self.assertEqual(summ["timed_streams"], 1)
            self.assertEqual(summ["total_predicted_n"], 32)
            self.assertEqual(summ["total_decode_tokens"], 30)
            self.assertGreater(summ["end_to_end_decode_tok_s"], 0.0)
            self.assertIsNone(summ["median_per_stream_tok_s"])
            self.assertIsNone(summ["p10_per_stream_tok_s"])
            self.assertIsNone(summ["estimated_all_turn_decode_tok_s"])
            self.assertIsNone(summ["estimated_all_turn_mean_decoding"])
            self.assertIsNone(summ["estimated_last_wave_overlap_s"])

        # 1-token terminal answer must report 0.0 decode rate (never divide 1 token by an EOF tail).
        def handle_one_tok(handler, method, path, body):
            handler.send_response(200)
            handler.end_headers()
            ev = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                  "timings": {"prompt_n": 10, "cache_n": 0, "predicted_n": 1, "predicted_ms": 0.0,
                              "predicted_per_second": 0.0}}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.flush()
            time.sleep(0.002)
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_one_tok) as srv:
            summ, rows = cc_turns_bench.run_level(srv.url, "m", sessions, 1, 1, 8, 0.0, 42)
            self.assertEqual(summ["completed_turns"], 1)
            self.assertEqual(rows[0]["decode_tokens"], 0)
            self.assertEqual(rows[0]["predicted_per_s"], 0.0)
            self.assertEqual(summ["median_per_stream_tok_s"], 0.0)
            self.assertEqual(summ["estimated_all_turn_decode_tok_s"], 0.0)
            self.assertGreater(summ["end_to_end_decode_tok_s"], 0.0)

    def test_load_and_pad_only_max_levels_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.jsonl"
            lines = []
            for i in range(10):
                row = {
                    "metadata": {"task_id": f"task-{i}", "tools": []},
                    "messages": [
                        {"role": "system", "content": f"sys-{i}"},
                        {"role": "user", "content": "u0"},
                        {"role": "assistant", "content": "a0"},
                        {"role": "user", "content": "u1"},
                        {"role": "assistant", "content": "a1"},
                    ],
                }
                lines.append(json.dumps(row))
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            args = cc_turns_bench.parse_args([
                "--sessions-file", str(path), "--levels", "1,2", "--turns", "2",
                "--target-ctx-tokens", "4096", "--out", str(Path(tmp) / "out.json"),
            ])
            loaded = cc_turns_bench.load_sessions(args, max(args.level_list))
            self.assertEqual(len(loaded), 2)

            # Fix 5: requesting 4 turns when file only has 2-turn sessions must fail explicitly.
            args4 = cc_turns_bench.parse_args([
                "--sessions-file", str(path), "--levels", "1", "--turns", "4",
                "--out", str(Path(tmp) / "out4.json"),
            ])
            with self.assertRaises(SystemExit) as ctx:
                cc_turns_bench.load_sessions(args4, 1)
            self.assertIn(">= 4 turns", str(ctx.exception))

            all_sessions = cc_turns_bench.build_synthetic_sessions(6, turns=3)
            orig_unselected = all_sessions[2]["cuts"][0][0]["content"]
            pad = cc_turns_bench.apply_target_ctx_padding(all_sessions, 4096, max_sessions=2)
            self.assertGreater(pad, 3000)
            # Only sessions 0..1 are padded; 2..5 stay untouched, and turns within a session share one system dict.
            self.assertIs(all_sessions[0]["cuts"][0][0], all_sessions[0]["cuts"][1][0])
            self.assertEqual(all_sessions[2]["cuts"][0][0]["content"], orig_unselected)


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

    def test_skewed_ttft_aggregate_decode_metrics(self):
        # Skewed TTFTs with 101 tokens each (100 post-first decode tokens) over server-timed [_decode_start, _decode_end].
        sessions = [
            {"completed": True, "error": None, "predicted_n": 101, "decode_tokens": 100, "stream_tok_s": 100.0,
             "_decode_start": 10.1, "_decode_end": 11.1},
            {"completed": True, "error": None, "predicted_n": 101, "decode_tokens": 100, "stream_tok_s": 100.0,
             "_decode_start": 12.8, "_decode_end": 13.8},
            {"completed": True, "error": None, "predicted_n": 101, "decode_tokens": 100, "stream_tok_s": 100.0,
             "_decode_start": 12.8, "_decode_end": 13.8},
        ]
        m = long_ctx_bench.compute_decode_metrics(sessions, wave_wall_s=3.85)
        self.assertEqual(m["completed_streams"], 3)
        self.assertEqual(m["timed_streams"], 3)
        self.assertEqual(m["total_predicted_n"], 303)
        self.assertEqual(m["total_decode_tokens"], 300)
        self.assertAlmostEqual(m["estimated_active_decode_span_s"], 3.7, places=3)
        self.assertAlmostEqual(m["estimated_agg_decode_tok_s"], 300.0 / 3.7, places=2)
        # Union of [10.1, 11.1] and [12.8, 13.8] is 2.0s -> 150.0 tok/s, mean concurrency 1.5.
        self.assertAlmostEqual(m["estimated_measured_decode_tok_s"], 150.0, places=2)
        self.assertAlmostEqual(m["estimated_mean_concurrent_decoding"], 1.5, places=2)
        self.assertAlmostEqual(m["e2e_decode_tok_s"], 303.0 / 3.85, places=2)
        self.assertEqual(m["median_per_stream_tok_s"], 100.0)
        self.assertEqual(m["mean_per_stream_tok_s"], 100.0)
        self.assertEqual(m["timing_note"], long_ctx_bench.TIMING_ESTIMATE_NOTE)
        self.assertNotIn("agg_decode_tok_s", m)
        self.assertNotIn("agg_decode_excl_ttft_tok_s", m)

        # Fix 2 (pass 4): when any completed stream lacks server timing, keep full token counts and return None rates.
        mixed = [
            {"completed": True, "error": None, "predicted_n": 16, "decode_tokens": 15, "stream_tok_s": 75.0,
             "_decode_start": 10.0, "_decode_end": 10.2},
            {"completed": True, "error": None, "predicted_n": 16, "decode_tokens": 15, "stream_tok_s": None,
             "_decode_start": None, "_decode_end": None},
        ]
        mm = long_ctx_bench.compute_decode_metrics(mixed, wave_wall_s=0.5)
        self.assertEqual(mm["completed_streams"], 2)
        self.assertEqual(mm["timed_streams"], 1)
        self.assertEqual(mm["total_predicted_n"], 32)
        self.assertEqual(mm["total_decode_tokens"], 30)
        self.assertAlmostEqual(mm["e2e_decode_tok_s"], 64.0, places=2)
        self.assertIsNone(mm["estimated_active_decode_span_s"])
        self.assertIsNone(mm["estimated_agg_decode_tok_s"])
        self.assertIsNone(mm["estimated_measured_decode_tok_s"])
        self.assertIsNone(mm["estimated_mean_concurrent_decoding"])
        self.assertIsNone(mm["median_per_stream_tok_s"])
        self.assertIsNone(mm["mean_per_stream_tok_s"])

        # 1-token sessions must report 0.0 decode rate (preserving 0.0 server rate) without fake EOF tail rate.
        one_tok = [
            {"completed": True, "error": None, "predicted_n": 1, "decode_tokens": 0, "stream_tok_s": 0.0,
             "_decode_start": None, "_decode_end": None},
        ]
        m1 = long_ctx_bench.compute_decode_metrics(one_tok, wave_wall_s=0.1001)
        self.assertEqual(m1["total_decode_tokens"], 0)
        self.assertEqual(m1["estimated_agg_decode_tok_s"], 0.0)
        self.assertEqual(m1["estimated_measured_decode_tok_s"], 0.0)
        self.assertEqual(m1["median_per_stream_tok_s"], 0.0)
        self.assertGreater(m1["e2e_decode_tok_s"], 0.0)

        # Server decode rate contract matches llama-server (pred_n - 1) / pred_ms and preserves 0.0.
        self.assertEqual(long_ctx_bench.server_decode_rate({"predicted_per_second": 0.0, "predicted_ms": 10.0}, 1), (0.0, 0.0))
        self.assertEqual(long_ctx_bench.server_decode_rate({"predicted_ms": 200.0}, 16), (75.0, 0.2))
        self.assertEqual(long_ctx_bench.server_decode_rate({"predicted_ms": 5.0}, 1), (0.0, 0.0))
        self.assertEqual(long_ctx_bench.server_decode_rate({}, 1), (None, 0.0))
        self.assertEqual(long_ctx_bench.server_decode_rate({}, 16), (None, 0.0))

    def test_incomplete_read_missing_accounting_and_empty_turn0_reply(self):
        # Fix 1 (pass 2): IncompleteRead mid-stream records structured transport error instead of crashing.
        class BrokenResp:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n'
                raise http.client.IncompleteRead(b"partial")

        with mock.patch("urllib.request.urlopen", return_value=BrokenResp()):
            r = long_ctx_bench.stream_chat("http://fake", "m", [{"role": "user", "content": "hi"}], 8)
        self.assertFalse(r["completed"])
        self.assertIn("IncompleteRead", r["error"])

        # Fix 6 (pass 3): HTTPError whose .read() raises IncompleteRead is caught cleanly.
        class BrokenHttpErr(urllib.error.HTTPError):
            def read(self, *args, **kwargs):
                raise http.client.IncompleteRead(b"")

        err = BrokenHttpErr("http://fake/v1/chat/completions", 503, "Service Unavailable", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=err):
            r = long_ctx_bench.stream_chat("http://fake", "m", [{"role": "user", "content": "hi"}], 8)
        self.assertFalse(r["completed"])
        self.assertIn("HTTP 503", r["error"])
        self.assertIn("error body unreadable", r["error"])

        # Fix 2 (pass 2): missing token accounting on terminal stream marks error explicitly.
        def handle_no_accounting(handler, method, path, body):
            handler.send_response(200)
            handler.end_headers()
            ev = {"choices": [{"delta": {"content": "hello"}, "finish_reason": "stop"}]}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_no_accounting) as srv:
            r = long_ctx_bench.stream_chat(srv.url, "m", [{"role": "user", "content": "hi"}], 8)
            self.assertFalse(r["completed"])
            self.assertIn("missing token accounting", r["error"])

        # Fix 7 (pass 5) + Fix 3 (pass 6): non-object SSE payloads and non-string delta fields fail cleanly.
        bad_payloads = (
            b"[]",
            b'"hello"',
            json.dumps({"choices": [{"delta": {"content": 123}}]}).encode(),
            json.dumps({"choices": [{"delta": {"reasoning_content": {"bad": 1}}}]}).encode(),
        )
        for bad_payload in bad_payloads:
            def handle_bad_sse(handler, method, path, body, payload=bad_payload):
                handler.send_response(200)
                handler.end_headers()
                handler.wfile.write(b"data: " + payload + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")

            with MockServer(handle_bad_sse) as srv:
                r = long_ctx_bench.stream_chat(srv.url, "m", [{"role": "user", "content": "hi"}], 8)
                self.assertFalse(r["completed"])
                self.assertIn("malformed SSE payload", r["error"])

        # Fix 7 (pass 7) + Fix 5 & 6 (pass 8): malformed/non-ASCII numeric accounting and cached_tokens > prompt_tokens.
        self.assertIsNone(long_ctx_bench._parse_int_field("\u00b2"))
        self.assertIsNone(long_ctx_bench._parse_int_field("+\u00b2"))
        self.assertIsNone(long_ctx_bench._parse_float_field("\u00b2"))
        bad_acct_events = (
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"completion_tokens": "unknown"}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"completion_tokens": "\u00b2"}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "timings": {"predicted_n": True}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "timings": {"predicted_n": 2.5}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "timings": {"predicted_n": 4, "prompt_n": "bad", "cache_n": 0}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "timings": {"predicted_n": 4, "prompt_n": "\u00b2", "cache_n": 0}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "timings": {"predicted_n": 4, "prompt_n": 10, "cache_n": False}},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 120}, "completion_tokens": 4}},
        )
        for bad_ev in bad_acct_events:
            def handle_bad_acct(handler, method, path, body, ev=bad_ev):
                handler.send_response(200)
                handler.end_headers()
                handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")

            with MockServer(handle_bad_acct) as srv:
                r = long_ctx_bench.stream_chat(srv.url, "m", [{"role": "user", "content": "hi"}], 8)
                self.assertFalse(r["completed"])
                self.assertIn("invalid token accounting", r["error"])

        # Fix 6 (pass 5) + Fix 2 (pass 6) + Fix 6 (pass 8): OpenAI usage fallback keeps unsplit prompt_tokens in
        # prompt_tokens_total without crediting it as fresh prompt_n, and rejects cached_tokens > prompt_tokens.
        self.assertEqual(
            long_ctx_bench.extract_prompt_cache_counts({}, {"prompt_tokens": 1020, "prompt_tokens_details": {"cached_tokens": 1000}}),
            (20, 1000, 1020),
        )
        self.assertEqual(
            long_ctx_bench.extract_prompt_cache_counts({}, {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 120}}),
            (None, None, None),
        )
        self.assertEqual(long_ctx_bench.extract_prompt_cache_counts({}, {"prompt_tokens": 500}), (None, None, 500))
        self.assertEqual(long_ctx_bench.extract_prompt_cache_counts({}, {"completion_tokens": 16}), (None, None, None))

        def handle_usage_only(handler, method, path, body):
            if path == "/metrics":
                send_text(handler, "")
                return
            handler.send_response(200)
            handler.end_headers()
            is_t1 = len(body["messages"]) > 2
            ev = (
                {"choices": [{"delta": {"content": "turn1 ok"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 1020, "prompt_tokens_details": {"cached_tokens": 1000}, "completion_tokens": 4}}
                if is_t1
                else {"choices": [{"delta": {"content": "turn0 ok"}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 500, "completion_tokens": 4}}
            )
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_usage_only) as srv, tempfile.TemporaryDirectory() as tmp:
            args = long_ctx_bench.parse_args([
                "--url", srv.url, "--model", "inkling", "--concurrency", "1",
                "--shared-k", "1", "--unique-k", "0", "--turn0-tokens", "4", "--turn1-tokens", "4",
                "--out", str(Path(tmp) / "usage_only.json"),
            ])
            summary = long_ctx_bench.run_point(args, 1, 1, 0)
            # Turn 0 had unsplit prompt_tokens=500 without cached_tokens: total_ctx=500, fresh prompt_n/prefill=None.
            self.assertIsNone(summary["turn0"]["total_prompt_tokens"])
            self.assertIsNone(summary["turn0"]["total_cache_tokens"])
            self.assertEqual(summary["turn0"]["median_ctx_tokens"], 500)
            self.assertEqual(summary["turn0_sessions"][0]["prompt_tokens_total"], 500)
            self.assertIsNone(summary["turn0"]["agg_prefill_tok_s"])
            self.assertIsNone(summary["turn0"]["e2e_turn0_input_tok_s"])
            self.assertIsNone(summary["turn0"]["median_prompt_tok_s"])
            # Turn 1 fell back to OpenAI usage.prompt_tokens + cached_tokens cleanly.
            self.assertEqual(summary["turn1"]["total_prompt_tokens"], 20)
            self.assertEqual(summary["turn1"]["total_cache_tokens"], 1000)
            self.assertEqual(summary["turn1"]["median_ctx_tokens"], 1020)
            self.assertAlmostEqual(summary["turn1"]["cache_hit_pct"], 98.04, places=2)

        # Fix 2 (pass 3): finish_reason=length with predicted_n < max_tokens fails explicitly.
        def handle_short_length(handler, method, path, body):
            handler.send_response(200)
            handler.end_headers()
            ev = {"choices": [{"delta": {"content": "evicted"}, "finish_reason": "length"}],
                  "timings": {"prompt_n": 100, "cache_n": 0, "predicted_n": 4, "predicted_ms": 20.0}}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_short_length) as srv:
            r = long_ctx_bench.stream_chat(srv.url, "m", [{"role": "user", "content": "hi"}], 128)
            self.assertFalse(r["completed"])
            self.assertIn("short length-terminated generation", r["error"])

        # Fix 4 (pass 3): first-chunk speculative burst does not distort aggregate decode rate.
        def handle_spec_burst(handler, method, path, body):
            if path == "/metrics":
                send_text(handler, "")
                return
            handler.send_response(200)
            handler.end_headers()
            handler.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "burst1_eight_tokens "}}]}).encode() + b"\n\n")
            handler.wfile.flush()
            time.sleep(0.005)
            done = {"choices": [{"delta": {"content": "burst2_eight_tokens"}, "finish_reason": "stop"}],
                    "timings": {"prompt_n": 500, "cache_n": 0, "predicted_n": 16, "predicted_ms": 200.0,
                                "predicted_per_second": 75.0}}
            handler.wfile.write(b"data: " + json.dumps(done).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_spec_burst) as srv, tempfile.TemporaryDirectory() as tmp:
            args = long_ctx_bench.parse_args([
                "--url", srv.url, "--model", "inkling", "--concurrency", "1",
                "--shared-k", "1", "--unique-k", "0", "--turn0-tokens", "16", "--turn1-tokens", "16",
                "--out", str(Path(tmp) / "burst.json"),
            ])
            summary = long_ctx_bench.run_point(args, 1, 1, 0)
            self.assertAlmostEqual(summary["turn1"]["estimated_agg_decode_tok_s"], 75.0, places=2)
            self.assertAlmostEqual(summary["turn1"]["estimated_measured_decode_tok_s"], 75.0, places=2)
            self.assertAlmostEqual(summary["turn1"]["median_per_stream_tok_s"], 75.0, places=2)

        # Fix 8 (pass 2): empty Turn 0 reply must fail explicitly and skip Turn 1 (never fabricate "Understood.").
        def handle_empty(handler, method, path, body):
            if path == "/metrics":
                send_text(handler, "")
                return
            handler.send_response(200)
            handler.end_headers()
            ev = {"choices": [{"delta": {}, "finish_reason": "stop"}],
                  "timings": {"prompt_n": 100, "cache_n": 0, "predicted_n": 1, "predicted_ms": 5.0}}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_empty) as srv, tempfile.TemporaryDirectory() as tmp:
            args = long_ctx_bench.parse_args([
                "--url", srv.url, "--model", "inkling", "--concurrency", "1",
                "--shared-k", "1", "--unique-k", "0", "--turn0-tokens", "3", "--turn1-tokens", "3",
                "--out", str(Path(tmp) / "out.json"),
            ])
            summary = long_ctx_bench.run_point(args, 1, 1, 0)
            chat_reqs = [b for _, p, b in srv.requests if p == "/v1/chat/completions"]
            self.assertEqual(len(chat_reqs), 1)
            self.assertEqual(summary["turn0"]["completed_sessions"], 0)
            self.assertEqual(summary["turn0"]["error_sessions"], 1)
            self.assertIn("empty reply", summary["turn0"]["errors"][0]["error"])
            self.assertEqual(summary["turn1"]["completed_sessions"], 0)
            with self.assertRaises(ValueError):
                long_ctx_bench.build_assistant_turn({"completed": True, "error": None,
                                                     "assistant_text": "", "assistant_reasoning": ""})

    def test_full_assistant_history_icl_and_spec_metrics(self):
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
            # Verify inter-chunk latency percentiles, exact decode rates, and spec-decode accept deltas.
            self.assertGreater(summary["turn1"]["icl_p50_ms"], 0.0)
            self.assertGreaterEqual(summary["turn1"]["icl_p99_ms"], summary["turn1"]["icl_p95_ms"])
            self.assertNotIn("itl_p50_ms", summary["turn1"])
            self.assertGreater(summary["turn1"]["estimated_agg_decode_tok_s"], 0.0)
            self.assertGreater(summary["turn1"]["mean_per_stream_tok_s"], 0.0)
            self.assertEqual(summary["turn1"]["timing_note"], long_ctx_bench.TIMING_ESTIMATE_NOTE)
            spec1 = summary["turn1"]["spec_decode"]
            self.assertEqual(spec1["draft_tokens"], 14.0)
            self.assertEqual(spec1["accepted_tokens"], 10.0)
            self.assertEqual(spec1["drafts"], 2.0)
            self.assertAlmostEqual(spec1["accept_rate"], 10.0 / 14.0, places=4)
            self.assertAlmostEqual(spec1["accept_len"], 6.0, places=4)
            self.assertEqual(spec1["accepted_per_pos"], {"0": 2.0, "1": 2.0})

    def test_sse_error_and_truncated_turn0_never_fed_to_turn1(self):
        for kind, expected_substr in (("error", "kv oom"), ("truncated", "truncated stream")):
            def handle(handler, method, path, body, kind=kind):
                if path == "/metrics":
                    send_text(handler, "")
                    return
                handler.send_response(200)
                handler.end_headers()
                ev = {"choices": [{"delta": {"content": "PARTIAL_LEAK"}}]}
                handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                if kind == "error":
                    handler.wfile.write(b"data: " + json.dumps({"error": {"message": "kv oom"}}).encode() + b"\n\n")

            with MockServer(handle) as srv, tempfile.TemporaryDirectory() as tmp:
                args = long_ctx_bench.parse_args([
                    "--url", srv.url, "--model", "inkling", "--concurrency", "1",
                    "--shared-k", "1", "--unique-k", "0", "--turn0-tokens", "3", "--turn1-tokens", "3",
                    "--out", str(Path(tmp) / "out.json"),
                ])
                summary = long_ctx_bench.run_point(args, 1, 1, 0)
                chat_reqs = [b for _, p, b in srv.requests if p == "/v1/chat/completions"]
                # Only Turn 0 was attempted; Turn 1 must NOT run or append partial reply.
                self.assertEqual(len(chat_reqs), 1)
                self.assertEqual(summary["turn0"]["completed_sessions"], 0)
                self.assertEqual(summary["turn0"]["error_sessions"], 1)
                self.assertIn(expected_substr, summary["turn0"]["errors"][0]["error"])
                self.assertEqual(summary["turn0_sessions"][0]["assistant_text"], "")
                self.assertEqual(summary["turn1"]["completed_sessions"], 0)
                self.assertEqual(summary["turn1"]["error_sessions"], 1)
                with self.assertRaises(ValueError):
                    long_ctx_bench.build_assistant_turn(summary["turn0_sessions"][0])

    def test_build_assistant_turn_preserves_reasoning(self):
        msg = long_ctx_bench.build_assistant_turn({"completed": True, "error": None,
                                                   "assistant_text": "answer", "assistant_reasoning": "think"})
        self.assertEqual(msg, {"role": "assistant", "content": "answer", "reasoning_content": "think"})

    def test_repeat_cold_prefill_uses_distinct_run_nonce_while_turn1_reuses_turn0_prefix(self):
        def handle(handler, method, path, body):
            if path == "/metrics":
                send_text(handler, "")
                return
            handler.send_response(200)
            handler.end_headers()
            ev = {"choices": [{"delta": {"content": "ok reply"}, "finish_reason": "stop"}],
                  "timings": {"prompt_n": 100, "cache_n": 0, "predicted_n": 4, "predicted_ms": 20.0}}
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle) as srv, tempfile.TemporaryDirectory() as tmp:
            args = long_ctx_bench.parse_args([
                "--url", srv.url, "--model", "inkling", "--concurrency", "2",
                "--shared-k", "0", "--unique-k", "1", "--turn0-tokens", "4", "--turn1-tokens", "4",
                "--out", str(Path(tmp) / "cold.json"),
            ])
            run1 = long_ctx_bench.run_point(args, 2, 0, 1)
            run1_reqs = [b for _, p, b in srv.requests if p == "/v1/chat/completions"]
            srv.requests.clear()
            run2 = long_ctx_bench.run_point(args, 2, 0, 1)
            run2_reqs = [b for _, p, b in srv.requests if p == "/v1/chat/completions"]

            # Distinct run_id across repeat runs guarantees cold Turn 0 even against the same server.
            self.assertNotEqual(run1["run_id"], run2["run_id"])
            r1_t0 = [r for r in run1_reqs if len(r["messages"]) == 2]
            r1_t1 = [r for r in run1_reqs if len(r["messages"]) == 4]
            r2_t0 = [r for r in run2_reqs if len(r["messages"]) == 2]
            self.assertEqual(len(r1_t0), 2)
            self.assertEqual(len(r1_t1), 2)
            self.assertEqual(len(r2_t0), 2)
            # Zero overlap between sessions in shared_k=0 and zero overlap between Run 1 and Run 2 Turn 0 prompts.
            self.assertNotEqual(r1_t0[0]["messages"][0]["content"], r1_t0[1]["messages"][0]["content"])
            self.assertNotEqual(r1_t0[0]["messages"][1]["content"], r1_t0[1]["messages"][1]["content"])
            for m1 in r1_t0:
                for m2 in r2_t0:
                    self.assertNotEqual(m1["messages"][0]["content"], m2["messages"][0]["content"])
                    self.assertNotEqual(m1["messages"][1]["content"], m2["messages"][1]["content"])
            # Within Run 1, each Turn 1 preserves its Turn 0 system + user prefix verbatim with cache_prompt=True.
            r1_t0_prefixes = {(m["messages"][0]["content"], m["messages"][1]["content"]) for m in r1_t0}
            for m1 in r1_t1:
                self.assertTrue(m1["cache_prompt"])
                self.assertIn((m1["messages"][0]["content"], m1["messages"][1]["content"]), r1_t0_prefixes)

        # Shared prefix mode (shared_k > 0): repeat runs still get distinct run_id, while sessions share prefix within a run.
        with MockServer(handle) as srv, tempfile.TemporaryDirectory() as tmp:
            args_shared = long_ctx_bench.parse_args([
                "--url", srv.url, "--model", "inkling", "--concurrency", "2",
                "--shared-k", "1", "--unique-k", "1", "--turn0-tokens", "4", "--turn1-tokens", "4",
                "--out", str(Path(tmp) / "shared.json"),
            ])
            s1 = long_ctx_bench.run_point(args_shared, 2, 1, 1)
            s1_t0 = [b for _, p, b in srv.requests if p == "/v1/chat/completions" and len(b["messages"]) == 2]
            srv.requests.clear()
            s2 = long_ctx_bench.run_point(args_shared, 2, 1, 1)
            s2_t0 = [b for _, p, b in srv.requests if p == "/v1/chat/completions" and len(b["messages"]) == 2]
            self.assertNotEqual(s1["run_id"], s2["run_id"])
            # Within s1, both sessions share identical system prompt and shared_repo_<run_id> header.
            self.assertEqual(s1_t0[0]["messages"][0]["content"], s1_t0[1]["messages"][0]["content"])
            self.assertIn(f"shared_repo_{s1['run_id']}", s1_t0[0]["messages"][1]["content"])
            self.assertIn(f"shared_repo_{s1['run_id']}", s1_t0[1]["messages"][1]["content"])
            self.assertNotEqual(s1_t0[0]["messages"][0]["content"], s2_t0[0]["messages"][0]["content"])

    def test_turn0_true_prefill_separated_from_e2e_wall_input_rate(self):
        # Fix 4 (pass 8) + Fix 1 (pass 9): agg_prefill_tok_s uses wave-wall prefill_span_s ending at
        # first-token delivery (capturing queue serialization while excluding Turn 0 reply decode tail),
        # distinct from median_prompt_tok_s (server timings.prompt_ms) and e2e_turn0_input_tok_s (total wall).
        def handle_slow_decode(handler, method, path, body):
            if path == "/metrics":
                send_text(handler, "")
                return
            handler.send_response(200)
            handler.end_headers()
            is_turn0 = len(body["messages"]) == 2
            if is_turn0:
                time.sleep(0.04)  # Prefill time before first token.
                handler.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "first"}}]}).encode() + b"\n\n")
                handler.wfile.flush()
                time.sleep(0.12)  # Slow Turn 0 decode tail after first token.
            ev = {
                "choices": [{"delta": {"content": " ok"}, "finish_reason": "stop"}],
                "timings": {"prompt_n": 1000 if is_turn0 else 20, "cache_n": 0 if is_turn0 else 1000,
                            "prompt_ms": 40.0 if is_turn0 else 5.0,
                            "predicted_n": 16, "predicted_ms": 120.0, "predicted_per_second": 125.0},
            }
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_slow_decode) as srv, tempfile.TemporaryDirectory() as tmp:
            args = long_ctx_bench.parse_args([
                "--url", srv.url, "--model", "inkling", "--concurrency", "1",
                "--shared-k", "1", "--unique-k", "0", "--turn0-tokens", "16", "--turn1-tokens", "16",
                "--out", str(Path(tmp) / "p0.json"),
            ])
            summary = long_ctx_bench.run_point(args, 1, 1, 0)
            t0 = summary["turn0"]
            # prefill_span_s ~0.04s excludes the 0.12s decode tail; median_prompt_tok_s comes from server prompt_ms.
            self.assertGreaterEqual(t0["prefill_span_s"], 0.03)
            self.assertLess(t0["prefill_span_s"], 0.10)
            self.assertGreater(t0["agg_prefill_tok_s"], t0["e2e_turn0_input_tok_s"] * 2.0)
            self.assertAlmostEqual(t0["median_prompt_tok_s"], 25000.0, places=1)
            self.assertGreater(t0["e2e_turn0_input_tok_s"], 0.0)

        # Serialized single-wave Turn 0 (n=2, shared_k=0): two 1000-tok prompts serialize 50ms each behind a lock
        # (both report server prompt_ms=50ms, then decode tail 80ms). max(prompt_ms) would overstate 40k tok/s,
        # while wave-wall prefill_span_s = ~100ms reports ~20k tok/s and still excludes the 80ms decode tail.
        prefill_lock = threading.Lock()

        def handle_serialized_wave(handler, method, path, body):
            if path == "/metrics":
                send_text(handler, "")
                return
            handler.send_response(200)
            handler.end_headers()
            is_turn0 = len(body["messages"]) == 2
            if is_turn0:
                with prefill_lock:
                    time.sleep(0.05)
                handler.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "first"}}]}).encode() + b"\n\n")
                handler.wfile.flush()
                time.sleep(0.08)
            ev = {
                "choices": [{"delta": {"content": " ok"}, "finish_reason": "stop"}],
                "timings": {"prompt_n": 1000 if is_turn0 else 20, "cache_n": 0 if is_turn0 else 1000,
                            "prompt_ms": 50.0 if is_turn0 else 5.0,
                            "predicted_n": 4, "predicted_ms": 80.0, "predicted_per_second": 37.5},
            }
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_serialized_wave) as srv, tempfile.TemporaryDirectory() as tmp:
            args_ser = long_ctx_bench.parse_args([
                "--url", srv.url, "--model", "inkling", "--concurrency", "2",
                "--shared-k", "0", "--unique-k", "1", "--turn0-tokens", "4", "--turn1-tokens", "4",
                "--out", str(Path(tmp) / "p_ser.json"),
            ])
            sum_ser = long_ctx_bench.run_point(args_ser, 2, 0, 1)
            t0_ser = sum_ser["turn0"]
            self.assertGreaterEqual(t0_ser["prefill_span_s"], 0.085)
            self.assertLess(t0_ser["agg_prefill_tok_s"], 25000.0)
            self.assertGreater(t0_ser["agg_prefill_tok_s"], t0_ser["e2e_turn0_input_tok_s"] * 1.2)
            self.assertAlmostEqual(t0_ser["median_prompt_tok_s"], 20000.0, places=1)

        # Two-stage seeded Turn 0 (shared_k > 0, n = 2): Turn 0a (50ms prefill + 80ms decode) + Turn 0b (40ms + 80ms)
        # -> prefill_span_s = ~90ms (excludes both 80ms decode tails, while wall_s is ~250ms).
        turn0_seen = {"n": 0}

        def handle_two_stage(handler, method, path, body):
            if path == "/metrics":
                send_text(handler, "")
                return
            handler.send_response(200)
            handler.end_headers()
            is_turn0 = len(body["messages"]) == 2
            if is_turn0:
                turn0_seen["n"] += 1
                is_seed = turn0_seen["n"] == 1
                p_n = 1000 if is_seed else 200
                c_n = 0 if is_seed else 800
                p_ms = 50.0 if is_seed else 40.0
                time.sleep(p_ms / 1000.0)
                handler.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "first"}}]}).encode() + b"\n\n")
                handler.wfile.flush()
                time.sleep(0.08)
            else:
                p_n, c_n, p_ms = 20, 1000, 5.0
            ev = {
                "choices": [{"delta": {"content": " ok"}, "finish_reason": "stop"}],
                "timings": {"prompt_n": p_n, "cache_n": c_n, "prompt_ms": p_ms,
                            "predicted_n": 4, "predicted_ms": 80.0, "predicted_per_second": 37.5},
            }
            handler.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            handler.wfile.write(b"data: [DONE]\n\n")

        with MockServer(handle_two_stage) as srv, tempfile.TemporaryDirectory() as tmp:
            args2 = long_ctx_bench.parse_args([
                "--url", srv.url, "--model", "inkling", "--concurrency", "2",
                "--shared-k", "1", "--unique-k", "1", "--turn0-tokens", "4", "--turn1-tokens", "4",
                "--out", str(Path(tmp) / "p2.json"),
            ])
            summary2 = long_ctx_bench.run_point(args2, 2, 1, 1)
            t0_2 = summary2["turn0"]
            self.assertGreaterEqual(t0_2["prefill_span_s"], 0.075)
            self.assertLess(t0_2["prefill_span_s"], 0.16)
            self.assertGreater(t0_2["agg_prefill_tok_s"], t0_2["e2e_turn0_input_tok_s"] * 1.8)
            self.assertAlmostEqual(t0_2["median_prompt_tok_s"], 12500.0, places=1)


if __name__ == "__main__":
    unittest.main()
