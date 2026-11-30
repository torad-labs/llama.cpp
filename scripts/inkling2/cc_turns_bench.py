#!/usr/bin/env python3
"""Real Claude Code multi-turn benchmark against a running Inkling 2 llama-server.

Replays real Claude Code 2.1.258 sessions (real system prompt, 25 real tool schemas,
and multi-turn user/assistant/tool message progressions) over /v1/chat/completions
with streaming enabled so we measure real TTFT, KV prefix-cache hits, per-token
decode speed, aggregate delivered tok/s, inter-token p50/p95/p99 latency, and
tool-call validity across concurrency levels (e.g. 1, 4, 8, 23 sessions).
"""
import argparse
import concurrent.futures
import json
import math
import statistics
import time
import urllib.error
import urllib.request


SHARED_CODE_BLOCK = (
    "def process_shard_batch(records, shard_id, epoch, threshold=0.85):\n"
    "    totals = {'accepted': 0, 'rejected': 0, 'checksum': 0}\n"
    "    for idx, rec in enumerate(records):\n"
    "        score = (rec['weight'] * ((idx + shard_id + epoch) % 97)) / 100.0\n"
    "        if score >= threshold:\n"
    "            totals['accepted'] += 1\n"
    "            totals['checksum'] ^= (rec['id'] * 2654435761) & 0xFFFFFFFF\n"
    "        else:\n"
    "            totals['rejected'] += 1\n"
    "    return totals\n\n"
)


def build_shared_code_prefix(approx_tokens, chars_per_token=2.45):
    """Build deterministic code text sized to approx_tokens on the Inkling 2 tokenizer."""
    if approx_tokens <= 0:
        return ""
    target_chars = int(approx_tokens * chars_per_token)
    parts = ["# Shared repository context snapshot\n"]
    cur = len(parts[0])
    block_id = 0
    while cur < target_chars:
        chunk = (
            f"# File src/shared_repo/module_{block_id:04d}.py (rev {block_id})\n"
            + SHARED_CODE_BLOCK.replace("process_shard_batch", f"process_shared_{block_id}")
        )
        parts.append(chunk)
        cur += len(chunk)
        block_id += 1
    return "".join(parts)


def pad_session_cuts(cuts, shared_prefix):
    """Prepend shared_prefix before any per-session system tail so cross-session prefix sharing holds."""
    if not shared_prefix:
        return cuts
    padded = []
    for prefix in cuts:
        msgs = [dict(m) for m in prefix]
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = shared_prefix + "\n\n" + (msgs[0].get("content") or "")
        else:
            msgs.insert(0, {"role": "system", "content": shared_prefix})
        padded.append(msgs)
    return padded


def normalize_messages(raw_msgs):
    """Normalize SWE-smith Claude Code traces to strict OpenAI /v1/chat/completions schema."""
    out = []
    pending_calls = []
    for idx, m in enumerate(raw_msgs):
        role = m.get("role")
        if role == "assistant":
            nm = {"role": "assistant", "content": m.get("content") or ""}
            tcs = m.get("tool_calls") or []
            pending_calls = []
            if tcs:
                norm_tcs = []
                for j, tc in enumerate(tcs):
                    fn = tc.get("function") or {}
                    name = fn.get("name") or ""
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        args_str = args
                    elif args is None:
                        args_str = "{}"
                    else:
                        args_str = json.dumps(args, separators=(",", ":"))
                    cid = tc.get("id") or f"call_{idx}_{j}"
                    pending_calls.append((cid, name))
                    norm_tcs.append({
                        "id": cid,
                        "type": tc.get("type") or "function",
                        "function": {"name": name, "arguments": args_str},
                    })
                nm["tool_calls"] = norm_tcs
            out.append(nm)
        elif role == "tool":
            cid = m.get("tool_call_id")
            name = m.get("name")
            if (not cid or not name) and pending_calls:
                p_cid, p_name = pending_calls.pop(0)
                cid = cid or p_cid
                name = name or p_name
            nm = {"role": "tool", "content": m.get("content") or ""}
            if cid:
                nm["tool_call_id"] = cid
            if name:
                nm["name"] = name
            out.append(nm)
        else:
            out.append({"role": role, "content": m.get("content") or ""})
    return out


def extract_turn_cuts(session, max_turns=4, max_chars=48000):
    msgs = normalize_messages(session.get("messages") or [])
    tools = (session.get("metadata") or {}).get("tools") or []
    # Build cumulative prefixes ending just before each assistant turn.
    cuts = []
    char_total = 0
    for i, m in enumerate(msgs):
        role = m.get("role")
        if role == "assistant" and i > 0:
            prefix = msgs[:i]
            if prefix[-1].get("role") in ("user", "tool") and char_total <= max_chars:
                cuts.append(prefix)
                if len(cuts) >= max_turns:
                    break
        char_total += len(json.dumps(m))
    return cuts, tools


def build_turn_payload(model, messages, tools, max_tokens, seed, temperature=1.0, top_p=1.0,
                       top_k=0, min_p=0.0, ignore_eos=False, cache_prompt=True):
    return {
        "model": model,
        "messages": messages,
        "tools": tools,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "ignore_eos": ignore_eos,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": cache_prompt,
        "seed": seed,
    }


def send_turn(url, model, messages, tools, max_tokens, seed, temperature=1.0, top_p=1.0,
              top_k=0, min_p=0.0, ignore_eos=False, cache_prompt=True):
    payload = build_turn_payload(
        model, messages, tools, max_tokens, seed,
        temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
        ignore_eos=ignore_eos, cache_prompt=cache_prompt,
    )
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    first_tok_t = None
    chunk_ts = []
    text_parts = []
    tool_calls = {}
    timings = {}
    usage = {}
    finish_reason = None

    try:
        resp_cm = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as exc:
        body = exc.read(4096).decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code} on /v1/chat/completions: {body}") from exc

    with resp_cm as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except json.JSONDecodeError:
                continue
            now = time.monotonic()
            if "timings" in ev and ev["timings"]:
                timings = ev["timings"]
            if "usage" in ev and ev["usage"]:
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                has_tok = False
                if delta.get("content"):
                    text_parts.append(delta["content"])
                    has_tok = True
                if delta.get("reasoning_content"):
                    has_tok = True
                if delta.get("tool_calls"):
                    has_tok = True
                    for tc in delta["tool_calls"]:
                        idx = tc.get("index", 0)
                        entry = tool_calls.setdefault(idx, {"name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["arguments"] += fn["arguments"]
                if has_tok:
                    if first_tok_t is None:
                        first_tok_t = now
                    chunk_ts.append(now)

    t1 = time.monotonic()
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else (t1 - t0) * 1000.0
    gen_s = (t1 - first_tok_t) if first_tok_t else 0.0
    itls_ms = [(chunk_ts[i] - chunk_ts[i - 1]) * 1000.0 for i in range(1, len(chunk_ts))]

    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or len(chunk_ts))
    prompt_n = int(timings.get("prompt_n") or 0)
    cache_n = int(timings.get("cache_n") or 0)
    pred_ms = float(timings.get("predicted_ms") or (gen_s * 1000.0))
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    queue_ms = float(timings.get("queue_ms") or 0.0)
    start_wait_ms = float(timings.get("start_wait_ms") or 0.0)
    pred_per_s = float(timings.get("predicted_per_second") or (pred_n / (pred_ms / 1000.0) if pred_ms > 0 else 0.0))

    valid_tools = 0
    invalid_tools = 0
    for tc in tool_calls.values():
        if tc["name"]:
            try:
                json.loads(tc["arguments"] or "{}")
                valid_tools += 1
            except json.JSONDecodeError:
                invalid_tools += 1

    return {
        "wall_s": t1 - t0,
        "ttft_ms": ttft_ms,
        "t_first": first_tok_t or t0,
        "t_end": t1,
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "prompt_ms": prompt_ms,
        "queue_ms": queue_ms,
        "start_wait_ms": start_wait_ms,
        "predicted_n": pred_n,
        "predicted_ms": pred_ms,
        "predicted_per_s": pred_per_s,
        "itls_ms": itls_ms,
        "finish_reason": finish_reason,
        "valid_tools": valid_tools,
        "invalid_tools": invalid_tools,
        "non_empty": bool(text_parts or tool_calls or pred_n > 0),
    }


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def run_level(url, model, sessions, concurrency, turns, max_tokens, stagger_s, seed,
              temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, ignore_eos=False, cache_prompt=True):
    chosen = sessions[:concurrency]
    results = []

    def worker(slot_idx, sess):
        if stagger_s > 0 and slot_idx > 0:
            time.sleep(stagger_s * slot_idx)
        cuts, tools = sess["cuts"][:turns], sess["tools"]
        sess_rows = []
        for ti, prefix in enumerate(cuts):
            r = send_turn(url, model, prefix, tools, max_tokens, seed + slot_idx * 100 + ti,
                          temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                          ignore_eos=ignore_eos, cache_prompt=cache_prompt)
            r["session_idx"] = slot_idx
            r["turn_idx"] = ti
            r["task_id"] = sess["task_id"]
            sess_rows.append(r)
        return sess_rows

    t_start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(worker, i, s) for i, s in enumerate(chosen)]
        for f in futs:
            results.extend(f.result())
    wall_s = time.monotonic() - t_start

    turn0 = [r for r in results if r["turn_idx"] == 0]
    later = [r for r in results if r["turn_idx"] > 0]
    all_itls = [x for r in results for x in r["itls_ms"]]

    total_pred = sum(r["predicted_n"] for r in results)
    total_prompt = sum(r["prompt_n"] for r in results)
    total_cache = sum(r["cache_n"] for r in results)
    per_stream_vals = [r["predicted_per_s"] for r in results if r["predicted_per_s"] > 0]
    later_per_stream_vals = [r["predicted_per_s"] for r in later if r["predicted_per_s"] > 0]
    med_per_stream_tps = statistics.median(per_stream_vals) if per_stream_vals else 0.0
    p10_per_stream_tps = pct(per_stream_vals, 10) if per_stream_vals else 0.0
    later_per_stream_tps = statistics.median(later_per_stream_vals) if later_per_stream_vals else med_per_stream_tps
    later_p10_per_stream_tps = pct(later_per_stream_vals, 10) if later_per_stream_vals else p10_per_stream_tps
    later_agg_est = later_per_stream_tps * concurrency
    for r in results:
        r["max_gap_ms"] = round(max(r["itls_ms"]), 2) if r["itls_ms"] else 0.0
        r["fixed_overhead_ms"] = round(max(0.0, r["ttft_ms"] - r["prompt_ms"]), 2)
        r["http_tok_overhead_ms"] = round(max(0.0, r["ttft_ms"] - r["prompt_ms"] - r["queue_ms"] - r["start_wait_ms"]), 2)
    max_gaps = [r["max_gap_ms"] for r in results if r["max_gap_ms"] > 0]
    later_prompt_ms = [r["prompt_ms"] for r in later]
    later_fixed_ms = [r["fixed_overhead_ms"] for r in later]
    later_queue_ms = [r["queue_ms"] for r in later]
    later_start_wait_ms = [r["start_wait_ms"] for r in later]
    later_http_tok_ms = [r["http_tok_overhead_ms"] for r in later]
    last_wave = [r for r in results if r["turn_idx"] == max(r["turn_idx"] for r in results)]
    if last_wave:
        w0 = max(r["t_first"] for r in last_wave)
        w1 = min(r["t_end"] for r in last_wave)
        overlap_s = max(0.0, w1 - w0)
    else:
        overlap_s = 0.0

    later_measured, later_decoding = measured_decode(later)
    all_measured, all_decoding = measured_decode(results)

    cache_hit_later = (
        100.0 * sum(r["cache_n"] for r in later) / max(1, sum(r["cache_n"] + r["prompt_n"] for r in later))
        if later else 0.0
    )
    summary = {
        "concurrency": concurrency,
        "turns_per_session": turns,
        "total_turns": len(results),
        "wall_s": round(wall_s, 2),
        "total_prompt_tokens": total_prompt,
        "total_cached_tokens": total_cache,
        "later_cache_hit_pct": round(cache_hit_later, 1),
        "total_predicted_tokens": total_pred,
        "end_to_end_decode_tok_s": round(total_pred / max(wall_s, 1e-6), 2),
        "median_per_stream_tok_s": round(med_per_stream_tps, 2),
        "p10_per_stream_tok_s": round(p10_per_stream_tps, 2),
        "later_turn_per_stream_tok_s": round(later_per_stream_tps, 2),
        "later_p10_per_stream_tok_s": round(later_p10_per_stream_tps, 2),
        "later_turn_aggregate_tok_s": round(later_agg_est, 2),
        "later_turn_measured_tok_s": round(later_measured, 2),
        "later_turn_mean_decoding": round(later_decoding, 2),
        "all_turn_measured_tok_s": round(all_measured, 2),
        "all_turn_mean_decoding": round(all_decoding, 2),
        "turn0_ttft_med_ms": round(statistics.median([r["ttft_ms"] for r in turn0]), 1) if turn0 else 0.0,
        "later_ttft_med_ms": round(statistics.median([r["ttft_ms"] for r in later]), 1) if later else 0.0,
        "later_prompt_ms_med": round(statistics.median(later_prompt_ms), 1) if later_prompt_ms else 0.0,
        "later_fixed_overhead_med_ms": round(statistics.median(later_fixed_ms), 1) if later_fixed_ms else 0.0,
        "later_queue_ms_med": round(statistics.median(later_queue_ms), 1) if later_queue_ms else 0.0,
        "later_start_wait_ms_med": round(statistics.median(later_start_wait_ms), 1) if later_start_wait_ms else 0.0,
        "later_http_tok_ms_med": round(statistics.median(later_http_tok_ms), 1) if later_http_tok_ms else 0.0,
        "itl_p50_ms": round(pct(all_itls, 50), 2),
        "itl_p95_ms": round(pct(all_itls, 95), 2),
        "itl_p99_ms": round(pct(all_itls, 99), 2),
        "max_gap_p50_ms": round(pct(max_gaps, 50), 2) if max_gaps else 0.0,
        "max_gap_p95_ms": round(pct(max_gaps, 95), 2) if max_gaps else 0.0,
        "max_gap_p99_ms": round(pct(max_gaps, 99), 2) if max_gaps else 0.0,
        "max_gap_max_ms": round(max(max_gaps), 2) if max_gaps else 0.0,
        "valid_tool_calls": sum(r["valid_tools"] for r in results),
        "invalid_tool_calls": sum(r["invalid_tools"] for r in results),
        "non_empty_turns": sum(1 for r in results if r["non_empty"]),
        "last_wave_overlap_s": round(overlap_s, 2),
    }
    return summary, results


def measured_decode(turns):
    """Tokens over the time some stream decodes, and the mean number decoding, from each turn's first token to its end.

    later_turn_aggregate_tok_s is the median per-stream rate times the user count: it assumes every user decodes at
    once, and reads high when turns do not overlap. This is what the streams produced together.
    """
    spans = [(r["t_first"], r["t_end"], r["predicted_n"]) for r in turns if r["t_end"] > r["t_first"]]
    if not spans:
        return 0.0, 0.0
    union = area = 0.0
    live = 0
    last = 0.0
    for t, step in sorted([(a, 1) for a, _, _ in spans] + [(b, -1) for _, b, _ in spans]):
        if live > 0:
            union += t - last
            area += live * (t - last)
        live += step
        last = t
    if union <= 0:
        return 0.0, 0.0
    return sum(n for _, _, n in spans) / union, area / union


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8103")
    ap.add_argument("--model", default="Inkling-2-Small-abliterated-e4853745-Q3_K_M-imatrix")
    ap.add_argument("--sessions-file", required=True)
    ap.add_argument("--levels", default="1,4,8,23")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-chars", type=int, default=48000)
    ap.add_argument("--target-ctx-tokens", type=int, default=0,
                    help="Optional target context in tokens via deterministic shared code prefix (e.g. 65536, 131072, 245760)")
    ap.add_argument("--stagger", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--no-cache-prompt", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if (args.turns < 1 or args.max_tokens < 1 or args.max_chars < 1 or args.target_ctx_tokens < 0 or
            args.temperature < 0 or not 0.0 < args.top_p <= 1.0 or args.top_k < 0 or not 0.0 <= args.min_p <= 1.0):
        ap.error("invalid turn, context, or sampling parameter")
    return args


def apply_target_ctx_padding(sessions, target_ctx_tokens):
    """Apply one deterministic shared code prefix to all sessions to reach target_ctx_tokens."""
    if target_ctx_tokens <= 0 or not sessions:
        return 0
    base_estimates = [
        (len(json.dumps(s["cuts"][0])) + len(json.dumps(s["tools"]))) / 3.2
        for s in sessions
    ]
    pad_tokens = max(0, target_ctx_tokens - int(statistics.median(base_estimates)))
    if pad_tokens <= 0:
        return 0
    shared_prefix = build_shared_code_prefix(pad_tokens)
    for sess in sessions:
        sess["cuts"] = pad_session_cuts(sess["cuts"], shared_prefix)
    return pad_tokens


def main():
    args = parse_args()
    effective_max_chars = max(args.max_chars, args.target_ctx_tokens * 3) if args.target_ctx_tokens > 0 else args.max_chars

    loaded = []
    with open(args.sessions_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            cuts, tools = extract_turn_cuts(row, max_turns=args.turns, max_chars=effective_max_chars)
            if len(cuts) >= min(2, args.turns):
                loaded.append({
                    "task_id": (row.get("metadata") or {}).get("task_id", f"sess-{idx}"),
                    "cuts": cuts,
                    "tools": tools,
                })
    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    need = max(levels)
    if len(loaded) < need:
        raise SystemExit(f"Need {need} sessions, only found {len(loaded)}")
    pad_tokens = apply_target_ctx_padding(loaded, args.target_ctx_tokens)
    print(f"Loaded {len(loaded)} real Claude Code sessions (tools={len(loaded[0]['tools'])}, "
          f"target_ctx_tokens={args.target_ctx_tokens}, pad_tokens={pad_tokens}); running levels {levels}", flush=True)

    report = {
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "seed": args.seed,
        },
        "target_ctx_tokens": args.target_ctx_tokens,
        "pad_tokens": pad_tokens,
        "levels": [],
    }
    for lvl in levels:
        print(f"=== Running concurrency={lvl}, turns={args.turns}, max_tokens={args.max_tokens} ===", flush=True)
        summ, rows = run_level(args.url, args.model, loaded, lvl, args.turns, args.max_tokens, args.stagger, args.seed,
                               temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
                               ignore_eos=args.ignore_eos, cache_prompt=not args.no_cache_prompt)
        print(json.dumps(summ), flush=True)
        report["levels"].append({"summary": summ, "turns": [{k: v for k, v in r.items() if k != "itls_ms"} for r in rows]})

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
