"""Unit tests for the agentic coding benchmark (agentic_bench.py), against a local mock llama-server."""
import contextlib
import http.server
import io
import json
import os
import tempfile
import threading
import unittest

import agentic_bench as ab


class MockServer:
    """A llama-server stand-in: streamed chat replies, /metrics, /ledger, /tokenize and /props."""

    def __init__(self, tool_call_turns=(0,), fail_turn=None, truncate=False, ledger_on=True, empty=False):
        self.requests = []
        self.lock = threading.Lock()
        self.cached = {}
        self.spec = {"draft_tokens": 0, "accepted_tokens": 0, "drafts": 0}
        self.ckpt = {"n": 0, "sum": 0, "max": 0}
        self.tool_call_turns = tool_call_turns
        self.fail_turn = fail_turn
        self.truncate = truncate
        self.ledger_on = ledger_on
        self.empty = empty
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _json(self, obj, code=200):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/metrics":
                    with outer.lock:
                        s = dict(outer.spec)
                    text = "".join(f"llamacpp:spec_decode_num_{k}_total {v}\n" for k, v in s.items())
                    text += f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="0"}} {s["accepted_tokens"]}\n'
                    body = text.encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/ledger":
                    with outer.lock:
                        slots = {"stage.ckpt_create": dict(outer.ckpt), "stage.ckpt_restore": {"n": 1, "sum": 500, "max": 500}}
                    self._json({"version": 1, "on": 1 if outer.ledger_on else 0, "slots": slots})
                elif self.path == "/props":
                    self._json({"default_generation_settings": {"n_ctx": 1 << 20}, "model_alias": "mock"})
                else:
                    self._json({"error": "not found"}, 404)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/tokenize":
                    self._json({"tokens": list(range(len(body["content"]) // 3))})
                    return
                with outer.lock:
                    outer.requests.append(body)
                msgs = body["messages"]
                turn = sum(1 for m in msgs if m["role"] == "assistant")
                if outer.fail_turn is not None and turn == outer.fail_turn:
                    self._json({"error": {"message": "context overflow"}}, 400)
                    return
                key = msgs[1]["content"][-60:]
                total = len(json.dumps(msgs)) // 3
                with outer.lock:
                    cache_n = min(outer.cached.get(key, 0), total - 1)
                    outer.cached[key] = total + 40
                    outer.spec["draft_tokens"] += 10
                    outer.spec["accepted_tokens"] += 4
                    outer.spec["drafts"] += 2
                    outer.ckpt["n"] += 2
                    outer.ckpt["sum"] += 3000
                    outer.ckpt["max"] = max(outer.ckpt["max"], 2000)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def ev(obj):
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                    self.wfile.flush()

                if not outer.empty:
                    ev({"choices": [{"delta": {"reasoning_content": "Look at the planner first."}}]})
                    ev({"choices": [{"delta": {"content": "Fix:\n```python\nx = 1\n"}}]})
                    ev({"choices": [{"delta": {"content": "```\nDone."}}]})
                if turn in outer.tool_call_turns and not outer.empty:
                    ev({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": f"call_t{turn}", "type": "function",
                                                               "function": {"name": "read_file", "arguments": '{"path": '}}]}}]})
                    ev({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"src/a.py"}'}}]}}]})
                if outer.truncate:
                    return
                pred = body["max_tokens"]
                ev({"choices": [{"delta": {}, "finish_reason": "length" if body.get("ignore_eos") else "stop"}],
                    "timings": {"prompt_n": total - cache_n, "cache_n": cache_n, "prompt_ms": 50.0,
                                "predicted_n": pred, "predicted_ms": 100.0, "predicted_per_second": (pred - 1) * 10.0},
                    "usage": {"prompt_tokens": total, "completion_tokens": pred}})
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}


def bench_args(url, **kw):
    argv = ["--url", url, "--think-s", "0", "--stagger-s", "0", "--allow-short-for-unit-test"]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return ab.parse_args(argv)


class TestWorkload(unittest.TestCase):
    def test_tools_are_25_unique_schemas_with_declared_required_fields(self):
        names = [t["function"]["name"] for t in ab.TOOLS]
        self.assertEqual(len(names), 25)
        self.assertEqual(len(set(names)), 25)
        for want in ("read_file", "edit_file", "grep", "run_tests", "git_diff"):
            self.assertIn(want, names)
        for t in ab.TOOLS:
            params = t["function"]["parameters"]
            self.assertEqual(params["type"], "object")
            self.assertTrue(set(params["required"]) <= set(params["properties"]), t["function"]["name"])
        for name in ab.TOOL_OUTPUT_KIND:
            self.assertIn(name, names)

    def test_texts_are_ascii_deterministic_and_sized(self):
        self.assertGreater(len(ab.SYSTEM_PROMPT), 4000)
        self.assertTrue(ab.SYSTEM_PROMPT.isascii())
        a = ab.make_repo("r1", 8000, 2.5)
        self.assertEqual(a, ab.make_repo("r1", 8000, 2.5))
        self.assertNotEqual(a[:5000], ab.make_repo("r2", 8000, 2.5)[:5000])
        self.assertTrue(a.isascii())
        self.assertGreaterEqual(len(a), 8000 * 2.5)
        self.assertLess(len(a), 8000 * 2.5 * 1.1)
        self.assertGreater(a.count("=== src/"), 3)

    def test_every_tool_output_kind_has_its_shape_and_size(self):
        markers = {"file_slice": "\t", "compiler_errors": "error", "test_failure": "AssertionError",
                   "diff": "diff --git", "grep": ":", "build_log": "Building CXX object"}
        for kind in ab.OUTPUT_KINDS:
            out = ab.make_tool_output(kind, "s", 2000, 2.5)
            self.assertEqual(out, ab.make_tool_output(kind, "s", 2000, 2.5))
            self.assertIn(markers[kind], out)
            self.assertTrue(out.isascii(), kind)
            self.assertGreaterEqual(len(out), 2000 * 2.5, kind)
            self.assertLess(len(out), 2000 * 2.5 * 1.5, kind)

    def test_parse_helpers(self):
        self.assertEqual(ab.parse_sizes("32k,64k,1500"), [32768, 65536, 1500])
        self.assertEqual(ab.size_label(200 * 1024), "200k")
        self.assertEqual(ab.parse_range("1000,4000", "x"), (1000.0, 4000.0))
        self.assertEqual(ab.parse_range("2", "x"), (2.0, 2.0))
        for bad in ("4,1", "-1,2", "1,2,3"):
            with self.assertRaises(ValueError):
                ab.parse_range(bad, "x")
        with self.assertRaises(ValueError):
            ab.parse_size("0")

    def test_fleet_plan_mixes_sizes_clusters_repos_and_staggers_arrivals(self):
        tiers = ab.parse_sizes(ab.parse_args([]).tiers)
        self.assertEqual(tiers, [200 * 1024, 240 * 1024])
        agents = ab.plan_level(23, tiers, 3, 1.0, 42, "fleet-c23", "run1")
        self.assertEqual({a["ctx_tokens"] for a in agents}, set(tiers))
        repos = {}
        for a in agents:
            repos.setdefault(a["repo_id"], []).append(a)
        self.assertEqual(len(repos), 8)  # 12 and 11 agents per tier, in clusters of 3
        self.assertTrue(all(len({x["ctx_tokens"] for x in g}) == 1 and len(g) <= 3 for g in repos.values()))
        delays = [a["start_delay_s"] for a in agents]
        self.assertEqual(delays[0], 0.0)
        self.assertEqual(delays, sorted(delays))
        self.assertGreater(delays[-1], 22 * 0.5 - 1e-6)
        self.assertEqual(agents, ab.plan_level(23, tiers, 3, 1.0, 42, "fleet-c23", "run1"))

    def test_runs_get_their_own_repositories_and_the_same_run_id_repeats_them(self):
        tiers = ab.parse_sizes("32k,64k")
        a = ab.plan_level(4, tiers, 2, 1.0, 42, "fleet-c4", "aaaa")
        b = ab.plan_level(4, tiers, 2, 1.0, 42, "fleet-c4", "bbbb")
        self.assertTrue({x["repo_id"] for x in a}.isdisjoint({x["repo_id"] for x in b}))
        self.assertEqual([x["start_delay_s"] for x in a], [x["start_delay_s"] for x in b])
        self.assertEqual(a, ab.plan_level(4, tiers, 2, 1.0, 42, "fleet-c4", "aaaa"))
        # the repository text comes from repo_id, so a new run sends a prompt the server has not cached
        self.assertNotEqual(ab.make_repo(a[0]["repo_id"], 2000, 2.5), ab.make_repo(b[0]["repo_id"], 2000, 2.5))
        r1, r2 = ab.parse_args([]), ab.parse_args([])
        self.assertNotEqual(r1.run_id, r2.run_id)
        self.assertEqual(ab.parse_args(["--run-id", "x1"]).run_id, "x1")

    def test_tier_plan_gives_every_agent_its_own_repo_by_default(self):
        args = ab.parse_args(["--mode", "tier", "--levels", "8"])
        points = list(ab.points(args))
        self.assertEqual([label for label, _ in points], ["tier200k-c8", "tier240k-c8"])
        for (_, agents), size in zip(points, [200, 240]):
            self.assertEqual({a["ctx_tokens"] for a in agents}, {size * 1024})
            self.assertEqual(len({a["repo_id"] for a in agents}), 8)

    def test_rejects_short_toy_benchmarks_by_default(self):
        for bad in (["--tiers", "4k"], ["--tiers", "64k,200k"], ["--max-tokens", "256"], ["--turns", "1"]):
            with self.assertRaises(SystemExit, msg=str(bad)):
                ab.parse_args(bad)

    def test_code_blocks(self):
        self.assertEqual(ab.count_code_blocks("a\n```py\nx\n```\n```\ny\n```"), (2, False))
        self.assertEqual(ab.count_code_blocks("```\nopen"), (0, True))
        self.assertEqual(ab.count_code_blocks(""), (0, False))

    def test_follow_up_messages(self):
        reply = {"content": "ok", "reasoning": "think", "tool_calls": [
            {"id": "c1", "name": "read_file", "arguments": '{"path": "a"}'},
            {"id": "", "name": "run_tests", "arguments": '{"target": "t"}'}]}
        msg, calls = ab.assistant_message(reply)
        self.assertEqual(msg["reasoning_content"], "think")
        self.assertEqual([c["id"] for c in calls], ["c1", "call_1"])
        out = ab.tool_results(calls, "s", 3000, 2.5, 1)
        self.assertEqual([m["role"] for m in out], ["tool", "tool"])
        self.assertEqual([m["tool_call_id"] for m in out], ["c1", "call_1"])
        self.assertEqual([m["name"] for m in out], ["read_file", "run_tests"])
        self.assertIn("\t", out[0]["content"])              # read_file returns a numbered file slice
        self.assertIn("AssertionError", out[1]["content"])  # run_tests returns a test failure
        # an unparsable call goes back as text, its output as a user message
        msg, calls = ab.assistant_message({"content": "x", "reasoning": "", "tool_calls": [{"id": "c", "name": "grep", "arguments": "{bad"}]})
        self.assertEqual(calls, [])
        self.assertNotIn("tool_calls", msg)
        out = ab.tool_results([], "s", 1000, 2.5, 2)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["role"], "user")
        self.assertIn("Continue with the task.", out[0]["content"])


class TestStreaming(unittest.TestCase):
    def test_stream_turn_reads_reply_tool_calls_and_timings(self):
        with MockServer() as srv:
            msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u" * 300}]
            r = ab.stream_turn(srv.url, "m", msgs, 600, 1, SAMPLING, ignore_eos=True)
        self.assertTrue(r["completed"], r["error"])
        self.assertEqual(r["content"], "Fix:\n```python\nx = 1\n```\nDone.")
        self.assertEqual(r["reasoning"], "Look at the planner first.")
        self.assertEqual(r["tool_calls"], [{"id": "call_t0", "name": "read_file", "arguments": '{"path": "src/a.py"}'}])
        self.assertEqual((r["valid_tools"], r["invalid_tools"]), (1, 0))
        self.assertEqual((r["code_blocks"], r["unbalanced_fence"]), (1, False))
        self.assertEqual(r["predicted_n"], 600)
        self.assertEqual(r["finish_reason"], "length")
        self.assertEqual(len(r["inter_chunk_ms"]), 4)
        self.assertGreater(r["prefill_tok_s"], 0)
        self.assertIsNotNone(r["decode_start"])
        body = srv.requests[0]
        self.assertEqual(len(body["tools"]), 25)
        self.assertTrue(body["stream"] and body["ignore_eos"] and body["cache_prompt"])
        self.assertEqual(body["tool_choice"], "none")  # the server refuses ignore_eos beside a tool-call grammar
        self.assertEqual((body["temperature"], body["top_p"], body["top_k"], body["min_p"]), (1.0, 1.0, 0, 0.0))

    def test_stream_turn_reports_http_errors_and_truncated_streams(self):
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        with MockServer(fail_turn=0) as srv:
            r = ab.stream_turn(srv.url, "m", msgs, 10, 1, SAMPLING)
        self.assertFalse(r["completed"])
        self.assertIn("HTTP 400", r["error"])
        with MockServer(truncate=True) as srv:
            r = ab.stream_turn(srv.url, "m", msgs, 10, 1, SAMPLING)
        self.assertFalse(r["completed"])
        self.assertIn("truncated", r["error"])
        r = ab.stream_turn("http://127.0.0.1:9", "m", msgs, 10, 1, SAMPLING, timeout=2)
        self.assertIn("transport error", r["error"])


class TestRun(unittest.TestCase):
    def test_multi_turn_point_grows_the_conversation_and_reports_metrics(self):
        with MockServer(tool_call_turns=(0, 2)) as srv:
            args = bench_args(srv.url, levels="2", tiers="2k,4k", turns=4, tool_tokens="1000,2000",
                              max_tokens=700, min_gen_tokens=512, chars_per_token=2.5)
            (label, agents), = ab.points(args)
            point = ab.run_point(args, label, agents, SAMPLING, 2.5)
            reqs = list(srv.requests)
        self.assertEqual(len(reqs), 8)
        by_agent = {}
        for body in reqs:
            by_agent.setdefault(body["messages"][1]["content"][-60:], []).append(body)
        self.assertEqual(len(by_agent), 2)
        for bodies in by_agent.values():
            bodies.sort(key=lambda b: len(b["messages"]))
            for prev, cur in zip(bodies, bodies[1:]):
                # every follow-up resends the previous prompt unchanged and appends the reply and its tool output
                self.assertEqual(cur["messages"][:len(prev["messages"])], prev["messages"])
                added = cur["messages"][len(prev["messages"]):]
                self.assertEqual(added[0]["role"], "assistant")
                out_chars = sum(len(m["content"]) for m in added[1:])
                self.assertGreaterEqual(out_chars, 1000 * 2.5 * 0.9)
                self.assertLess(out_chars, 2000 * 2.5 * 1.6)
            self.assertEqual(bodies[1]["messages"][-1]["role"], "tool")      # turn 0 called read_file
            self.assertEqual(bodies[1]["messages"][-1]["tool_call_id"], "call_t0")
            self.assertEqual(bodies[2]["messages"][-1]["role"], "user")      # turn 1 made no call
            self.assertTrue(all(512 <= b["max_tokens"] <= 700 and b["ignore_eos"] for b in bodies))
        sizes = sorted(len(bodies[0]["messages"][1]["content"]) for bodies in by_agent.values())
        self.assertGreater(sizes[1], sizes[0] * 1.6)  # the 2k and 4k repositories

        s = point["summary"]
        self.assertEqual((s["turns"], s["completed_turns"], s["error_turns"]), (8, 8, 0))
        self.assertIsNotNone(s["ttft_cold_p50_ms"])
        self.assertIsNotNone(s["ttft_cached_p95_ms"])
        self.assertGreater(s["cache_hit_pct_cached_turns"], 50.0)
        self.assertEqual(s["cache_hit_pct_turn0"], 0.0)
        self.assertGreater(s["active_agg_decode_tok_s"], 0)
        self.assertGreater(s["e2e_decode_tok_s"], 0)
        self.assertIsNotNone(s["per_stream_tok_s_p10"])
        self.assertIsNotNone(s["icl_p99_ms"])
        self.assertEqual(s["spec_accept_rate"], 0.4)
        self.assertEqual(s["spec_mean_len"], 3.0)
        self.assertEqual(s["checkpoints"]["ckpt_create"]["n"], 16)
        self.assertEqual(s["checkpoints"]["ckpt_create"]["per_turn"], 2.0)
        self.assertEqual(s["checkpoints"]["ckpt_create"]["mean_ms"], 1.5)
        self.assertEqual(s["checkpoints"]["ckpt_restore"]["n"], 0)
        self.assertEqual(s["tool_calls"], 4)
        self.assertEqual(s["tool_calls_valid"], 4)
        self.assertEqual(s["code_blocks"], 8)
        self.assertEqual(s["unbalanced_fences"], 0)
        self.assertEqual([t["turn"] for t in point["turns"][:4]], [0, 1, 2, 3])
        out = io.StringIO()
        ab.print_summary(point, file=out)
        self.assertIn("ckpt       create 16 (2.00/turn", out.getvalue())

    def test_a_failed_turn_ends_its_session_and_is_reported(self):
        with MockServer(fail_turn=1, ledger_on=False) as srv:
            args = bench_args(srv.url, levels="1", tiers="2k", turns=4, tool_tokens="1000", chars_per_token=2.5)
            (label, agents), = ab.points(args)
            point = ab.run_point(args, label, agents, SAMPLING, 2.5)
        s = point["summary"]
        self.assertEqual((s["turns"], s["completed_turns"], s["error_turns"]), (2, 1, 1))
        self.assertIn("context overflow", s["errors"][0]["error"])
        self.assertIsNone(s["checkpoints"])

    def test_an_empty_reply_is_counted_and_the_session_goes_on(self):
        with MockServer(empty=True) as srv:
            args = bench_args(srv.url, levels="1", tiers="2k", turns=3, tool_tokens="1000", chars_per_token=2.5)
            (label, agents), = ab.points(args)
            s = ab.run_point(args, label, agents, SAMPLING, 2.5)["summary"]
            self.assertEqual(len(srv.requests), 3)
        self.assertEqual((s["completed_turns"], s["error_turns"], s["empty_replies"]), (3, 0, 3))

    def test_natural_eos_mode_requests_max_tokens_without_ignore_eos(self):
        with MockServer() as srv:
            args = bench_args(srv.url, levels="1", tiers="2k", turns=2, min_gen_tokens=0, max_tokens=900,
                              chars_per_token=2.5)
            (label, agents), = ab.points(args)
            ab.run_point(args, label, agents, SAMPLING, 2.5)
            self.assertTrue(all(b["max_tokens"] == 900 and not b["ignore_eos"] and b["tool_choice"] == "auto"
                                for b in srv.requests))

    def test_main_calibrates_writes_json_and_dry_run_needs_no_server(self):
        with MockServer() as srv, tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.json")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = ab.main(["--url", srv.url, "--levels", "1", "--tiers", "2k", "--turns", "2", "--think-s", "0",
                              "--allow-short-for-unit-test", "--out", out])
            self.assertEqual(rc, 0)
            with open(out) as f:
                report = json.load(f)
        self.assertEqual(report["bench"], "agentic")
        self.assertAlmostEqual(report["chars_per_token"], 3.0, delta=0.05)
        self.assertEqual(report["points"][0]["summary"]["completed_turns"], 2)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(ab.main(["--url", "http://127.0.0.1:9", "--dry-run"]), 0)
        plan = json.loads(buf.getvalue())
        self.assertEqual([p["label"] for p in plan["points"]], ["fleet-c1", "fleet-c8", "fleet-c23"])
        for bad in (["--levels", "0"], ["--tool-tokens", "5,1"], ["--cluster-size", "0"], ["--tiers", "0"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                ab.parse_args(bad)

    def test_aggregate_prefill_counts_overlapping_prompt_reads_once(self):
        turn = lambda a, b, n: {"prefill_start": a, "prefill_end": b, "prompt_n": n}
        # 1000 tokens each over [0, 2] and [1, 3], 100 inside them, 500 over [5, 6]: 2600 tokens in 4 s, not 5.3
        turns = [turn(0.0, 2.0, 1000), turn(1.0, 3.0, 1000), turn(5.0, 6.0, 500), turn(1.5, 1.8, 100)]
        self.assertEqual(ab.aggregate_prefill(turns), round(2600 / 4.0, 1))
        self.assertEqual(ab.aggregate_prefill([turn(0.0, 2.0, 1000)]), 500.0)
        self.assertIsNone(ab.aggregate_prefill([]))
        self.assertIsNone(ab.aggregate_prefill([{"prefill_start": None, "prefill_end": None, "prompt_n": 0}]))

    def test_ledger_diff(self):
        before = {"stage.ckpt_create": {"n": 10, "sum": 1000, "max": 50}}
        after = {"stage.ckpt_create": {"n": 13, "sum": 7000, "max": 5975924}, "stage.ckpt_restore": {"n": 2, "sum": 400, "max": 300}}
        d = ab.diff_ledger(before, after, 3)
        assert d is not None
        self.assertEqual(d["ckpt_create"], {"n": 3, "sum_ms": 6.0, "mean_ms": 2.0, "max_ms_since_start": 5975.92, "per_turn": 1.0})
        self.assertEqual(d["ckpt_restore"]["n"], 2)
        self.assertIsNone(ab.diff_ledger(None, after, 3))


if __name__ == "__main__":
    unittest.main()
