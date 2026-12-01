#!/usr/bin/env python3
"""Parallel long-context multi-turn decode benchmark for llama-server.

Supports both:
  - Shared repo prefix + unique per-session code (--shared-k 240 --unique-k 4):
    Prefills session 0 first so the shared repo KV prefix is cached once, then
    waves all N sessions concurrently (exercising --prefix-copy across all N
    slots + unique per-session KV) before running Turn 1 concurrent decode at
    full context across all N slots.
  - Pure unique context (--shared-k 0 --unique-k 250):
    Zero prefix sharing; every session prefills 100% unique code tokens.
  - Multi-point sweeps over --levels (e.g. 1,8,23) and --contexts (e.g. 64,128,240).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import re
import statistics
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


CODE_BLOCK = (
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

SPEC_METRIC_NAMES = ("draft_tokens", "accepted_tokens", "drafts")
SPEC_PER_POS_RE = re.compile(
    r'^llamacpp:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\}\s+(\S+)$',
    re.MULTILINE,
)
TIMING_ESTIMATE_NOTE = "intervals reconstructed from client completion anchor minus server predicted_ms"


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(p / 100.0 * len(ordered))) - 1))
    return ordered[idx]


def parse_int_list(spec: str, name: str, minimum: int = 1) -> list[int]:
    values = []
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            raise ValueError(f"{name} has an empty entry")
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError(f"{name} entry {token!r} is not an integer") from exc
        if value < minimum:
            raise ValueError(f"{name} entry {value} must be >= {minimum}")
        values.append(value)
    if not values:
        raise ValueError(f"{name} must contain at least one value")
    return values


def build_sweep_plan(concurrency: int, shared_k: int, unique_k: int,
                     levels: str | None = None, contexts: str | None = None) -> list[dict]:
    level_list = parse_int_list(levels, "--levels", minimum=1) if levels else [concurrency]
    if contexts:
        ctx_list = parse_int_list(contexts, "--contexts", minimum=1)
        ctx_pairs = []
        for ctx_k in ctx_list:
            if shared_k == 0:
                ctx_pairs.append((0, ctx_k))
            elif ctx_k > unique_k:
                ctx_pairs.append((ctx_k - unique_k, unique_k))
            else:
                ctx_pairs.append((0, ctx_k))
    else:
        ctx_pairs = [(shared_k, unique_k)]

    plan = []
    for pt_shared, pt_unique in ctx_pairs:
        for lvl in level_list:
            plan.append({
                "concurrency": lvl,
                "context_k": pt_shared + pt_unique,
                "shared_k": pt_shared,
                "unique_k": pt_unique,
            })
    return plan


def make_code_blob(tag: str, approx_tokens: int) -> str:
    if approx_tokens <= 0:
        return ""
    # Calibrated on Inkling 2 tokenizer: ~2.45 chars/token for this Python block.
    target_chars = int(approx_tokens * 2.45)
    parts = [f"# Repository module snapshot ({tag})\n"]
    cur = len(parts[0])
    block_id = 0
    while cur < target_chars:
        chunk = (
            f"# File src/{tag}/module_{block_id:04d}.py (rev {block_id})\n"
            + CODE_BLOCK.replace("process_shard_batch", f"process_{tag}_{block_id}")
        )
        parts.append(chunk)
        cur += len(chunk)
        block_id += 1
    return "".join(parts)


def parse_spec_metrics(metrics_text: str) -> dict | None:
    values = {}
    for name in SPEC_METRIC_NAMES:
        m = re.search(rf"^llamacpp:spec_decode_num_{name}_total\s+(\S+)$", metrics_text, re.MULTILINE)
        if m is None:
            return None
        values[name] = float(m.group(1))
    per_pos = {int(pos): float(val) for pos, val in SPEC_PER_POS_RE.findall(metrics_text)}
    values["accepted_per_pos"] = per_pos
    return values


def scrape_spec_metrics(url: str, timeout: float = 15.0) -> dict | None:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except (http.client.HTTPException, urllib.error.URLError, OSError, TimeoutError):
        return None
    return parse_spec_metrics(body)


def diff_spec_metrics(before: dict | None, after: dict | None) -> dict | None:
    if before is None or after is None:
        return None
    draft_tokens = max(0.0, after["draft_tokens"] - before["draft_tokens"])
    accepted_tokens = max(0.0, after["accepted_tokens"] - before["accepted_tokens"])
    drafts = max(0.0, after["drafts"] - before["drafts"])
    before_pos = before.get("accepted_per_pos") or {}
    after_pos = after.get("accepted_per_pos") or {}
    per_pos = {
        str(pos): round(max(0.0, after_pos[pos] - before_pos.get(pos, 0.0)), 1)
        for pos in sorted(after_pos)
    }
    return {
        "draft_tokens": round(draft_tokens, 1),
        "accepted_tokens": round(accepted_tokens, 1),
        "drafts": round(drafts, 1),
        "accept_rate": round(accepted_tokens / draft_tokens, 4) if draft_tokens > 0 else None,
        "accept_len": round(1.0 + accepted_tokens / drafts, 4) if drafts > 0 else None,
        "accepted_per_pos": per_pos,
    }


def build_chat_payload(model: str, messages: list[dict], max_tokens: int,
                       temperature: float = 1.0, top_p: float = 1.0,
                       top_k: int = 0, min_p: float = 0.0, seed: int = 42,
                       cache_prompt: bool = True) -> dict:
    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "seed": seed,
        "cache_prompt": cache_prompt,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def format_stream_error(err) -> str:
    if isinstance(err, dict):
        msg = err.get("message")
        if msg:
            return f"stream error: {msg}"
        return "stream error: " + json.dumps(err, separators=(",", ":"))
    return f"stream error: {err}"


def read_http_error_body(exc: urllib.error.HTTPError, limit: int = 4096) -> str:
    try:
        return exc.read(limit).decode("utf-8", errors="replace")
    except Exception as read_exc:
        return f"<error body unreadable: {type(read_exc).__name__}: {read_exc}>"
    finally:
        try:
            exc.close()
        except Exception:
            pass


def _parse_int_field(val) -> int | None:
    """Parse an integer accounting field strictly (rejects bool, non-int float, and non-ASCII strings)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if math.isfinite(val) and val.is_integer() else None
    if isinstance(val, str):
        s = val.strip()
        if not s or not s.isascii():
            return None
        digits = s[1:] if s[0] in ("+", "-") else s
        if not digits or not digits.isdigit():
            return None
        try:
            return int(s)
        except (ValueError, TypeError):
            return None
    return None


def _parse_float_field(val) -> float | None:
    """Parse a finite float timing field safely (rejects bool and non-ASCII/non-numeric strings)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip()
        if not s or not s.isascii():
            return None
        try:
            f = float(s)
        except (ValueError, TypeError):
            return None
        return f if math.isfinite(f) else None
    return None


def server_prompt_rate(timings: dict, prompt_n: int | None) -> tuple[float | None, float | None]:
    """Return (prompt_tok_s, prompt_ms) from server timings; None when unavailable."""
    raw_pps = _parse_float_field(timings.get("prompt_per_second"))
    raw_ms = _parse_float_field(timings.get("prompt_ms"))
    if raw_pps is not None and raw_pps < 0:
        raw_pps = None
    if raw_ms is not None and raw_ms < 0:
        raw_ms = None
    if raw_pps is None and raw_ms is None:
        return None, None
    if raw_pps is not None:
        if raw_ms is not None:
            return raw_pps, raw_ms
        if prompt_n is not None and prompt_n > 0 and raw_pps > 0:
            return raw_pps, (prompt_n / raw_pps) * 1000.0
        return raw_pps, (0.0 if prompt_n == 0 else None)
    if prompt_n is None:
        return None, raw_ms
    if raw_ms is not None and raw_ms > 0:
        return prompt_n / (raw_ms / 1000.0), raw_ms
    if prompt_n == 0 and raw_ms == 0.0:
        return 0.0, 0.0
    return None, raw_ms


def server_decode_rate(timings: dict, pred_n: int) -> tuple[float | None, float]:
    """Return (server_tok_s, server_decode_s) matching llama-server post-first (pred_n - 1) timing."""
    raw_pps = _parse_float_field(timings.get("predicted_per_second"))
    raw_ms = _parse_float_field(timings.get("predicted_ms"))
    if raw_pps is not None and raw_pps < 0:
        raw_pps = None
    if raw_ms is not None and raw_ms < 0:
        raw_ms = None
    if raw_pps is None and raw_ms is None:
        return None, 0.0
    pred_ms = raw_ms if raw_ms is not None else 0.0
    if raw_pps is not None:
        pps = raw_pps
        if pred_n <= 1:
            return pps, 0.0
        decode_s = (pred_ms / 1000.0) if pred_ms > 0 else ((pred_n - 1) / pps if pps > 0 else 0.0)
        return pps, decode_s
    if pred_n <= 1:
        return 0.0, 0.0
    if pred_ms > 0:
        decode_s = pred_ms / 1000.0
        return (pred_n - 1) / decode_s, decode_s
    return None, 0.0


def build_assistant_turn(result: dict) -> dict:
    """Reconstruct the full Turn 0 assistant message so Turn 1 preserves KV prefix caching."""
    if result.get("error") or result.get("completed") is False:
        raise ValueError(f"cannot build assistant turn from incomplete response: {result.get('error')}")
    content = result.get("assistant_text") or ""
    reasoning = result.get("assistant_reasoning") or ""
    if not content and not reasoning:
        raise ValueError("cannot build assistant turn from empty assistant reply")
    if reasoning:
        return {"role": "assistant", "content": content, "reasoning_content": reasoning}
    return {"role": "assistant", "content": content}


def compute_decode_metrics(sessions: list[dict], wave_wall_s: float) -> dict:
    """Compute exact token/e2e/per-stream metrics and estimated aggregate decode rates over reconstructed spans."""
    completed = [s for s in sessions if s.get("completed") and not s.get("error")]
    completed_streams = len(completed)
    total_pred = sum(s["predicted_n"] for s in completed)
    total_decode_tokens = sum(max(0, s["predicted_n"] - 1) for s in completed)
    stream_rates = [s["stream_tok_s"] for s in completed if s.get("stream_tok_s") is not None]
    timed_streams = len(stream_rates)
    all_streams_timed = completed_streams > 0 and timed_streams == completed_streams

    spans = []
    all_spans_timed = all_streams_timed
    if all_spans_timed:
        for s in completed:
            d_tok = max(0, s["predicted_n"] - 1)
            if d_tok == 0:
                continue
            d_start = s.get("_decode_start")
            d_end = s.get("_decode_end")
            if d_start is None or d_end is None or d_end <= d_start:
                all_spans_timed = False
                break
            spans.append((d_start, d_end, d_tok))

    if not all_spans_timed:
        est_active_span_s = None
        est_agg_tok_s = None
        est_measured_tok_s = None
        est_mean_concurrent = None
    elif not spans:
        est_active_span_s = 0.0
        est_agg_tok_s = 0.0
        est_measured_tok_s = 0.0
        est_mean_concurrent = 0.0
    else:
        active_span_s = max(e for _, e, _ in spans) - min(st for st, _, _ in spans)
        union_s = area = 0.0
        live = 0
        last = 0.0
        for t, step in sorted([(a, 1) for a, _, _ in spans] + [(b, -1) for _, b, _ in spans]):
            if live > 0:
                union_s += t - last
                area += live * (t - last)
            live += step
            last = t
        est_active_span_s = round(active_span_s, 3)
        est_agg_tok_s = round(total_decode_tokens / active_span_s, 2) if active_span_s > 0 else None
        est_measured_tok_s = round(total_decode_tokens / union_s, 2) if union_s > 0 else None
        est_mean_concurrent = round(area / union_s, 2) if union_s > 0 else None

    return {
        "completed_streams": completed_streams,
        "timed_streams": timed_streams,
        "total_predicted_n": total_pred,
        "total_decode_tokens": total_decode_tokens,
        "e2e_decode_tok_s": round(total_pred / wave_wall_s, 2) if wave_wall_s > 0 else 0.0,
        "estimated_active_decode_span_s": est_active_span_s,
        "estimated_agg_decode_tok_s": est_agg_tok_s,
        "estimated_measured_decode_tok_s": est_measured_tok_s,
        "estimated_mean_concurrent_decoding": est_mean_concurrent,
        "median_per_stream_tok_s": round(statistics.median(stream_rates), 2) if all_streams_timed else None,
        "mean_per_stream_tok_s": round(statistics.mean(stream_rates), 2) if all_streams_timed else None,
        "timing_note": TIMING_ESTIMATE_NOTE,
    }


def _check_accounting_fields(timings: dict, usage: dict) -> str | None:
    """Return an invalid-token-accounting error if any present prompt/cache/timing field is malformed or impossible."""
    checks = [
        ("timings.prompt_n", timings.get("prompt_n")),
        ("timings.cache_n", timings.get("cache_n")),
        ("usage.prompt_tokens", usage.get("prompt_tokens")),
    ]
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        checks.append(("usage.prompt_tokens_details.cached_tokens", details.get("cached_tokens")))
    parsed_ints = {}
    for label, raw in checks:
        if raw is None:
            continue
        parsed = _parse_int_field(raw)
        if parsed is None or parsed < 0:
            return f"invalid token accounting: malformed {label}={raw!r}"
        parsed_ints[label] = parsed
    usage_prompt = parsed_ints.get("usage.prompt_tokens")
    usage_cached = parsed_ints.get("usage.prompt_tokens_details.cached_tokens")
    timings_cache = parsed_ints.get("timings.cache_n")
    if usage_prompt is not None and usage_cached is not None and usage_cached > usage_prompt:
        return f"invalid token accounting: cached_tokens={usage_cached} > prompt_tokens={usage_prompt}"
    if usage_prompt is not None and timings_cache is not None and timings_cache > usage_prompt:
        return f"invalid token accounting: cache_n={timings_cache} > prompt_tokens={usage_prompt}"
    for label, raw in (
        ("timings.predicted_ms", timings.get("predicted_ms")),
        ("timings.predicted_per_second", timings.get("predicted_per_second")),
        ("timings.prompt_ms", timings.get("prompt_ms")),
        ("timings.prompt_per_second", timings.get("prompt_per_second")),
    ):
        if raw is None:
            continue
        parsed_f = _parse_float_field(raw)
        if parsed_f is None or parsed_f < 0:
            return f"invalid token accounting: malformed {label}={raw!r}"
    return None


def extract_prompt_cache_counts(timings: dict, usage: dict) -> tuple[int | None, int | None, int | None]:
    """Return (prompt_n, cache_n, prompt_tokens_total) from timings or OpenAI usage; None when unavailable."""
    raw_cache = timings.get("cache_n")
    if raw_cache is None:
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            raw_cache = details.get("cached_tokens")
    cache_n = _parse_int_field(raw_cache)

    parsed_prompt = _parse_int_field(timings.get("prompt_n"))
    parsed_usage_prompt = _parse_int_field(usage.get("prompt_tokens"))
    if parsed_prompt is not None:
        prompt_n = parsed_prompt
        if cache_n is not None:
            prompt_tokens_total = prompt_n + cache_n
        elif parsed_usage_prompt is not None:
            prompt_tokens_total = parsed_usage_prompt
        else:
            prompt_tokens_total = None
    elif parsed_usage_prompt is not None:
        prompt_tokens_total = parsed_usage_prompt
        # Never credit unsplit usage.prompt_tokens as fresh prompt_n when cached_tokens is absent.
        if cache_n is not None:
            if cache_n > prompt_tokens_total:
                return None, None, None
            prompt_n = prompt_tokens_total - cache_n
        else:
            prompt_n = None
    else:
        prompt_n = None
        prompt_tokens_total = None
    return prompt_n, cache_n, prompt_tokens_total


def stream_chat(url: str, model: str, messages: list[dict], max_tokens: int,
                temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0,
                min_p: float = 0.0, seed: int = 42) -> dict:
    body = json.dumps(build_chat_payload(
        model, messages, max_tokens,
        temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p, seed=seed,
    )).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    t_first = None
    t_last = None
    chunk_ts = []
    content_chunks = []
    reasoning_chunks = []
    usage = {}
    timings = {}
    finish_reason = None
    saw_done = False
    stream_error = None

    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    saw_done = True
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError as exc:
                    stream_error = f"malformed SSE JSON: {exc}"
                    break
                if not isinstance(obj, dict):
                    stream_error = f"malformed SSE payload: expected JSON object, got {type(obj).__name__}"
                    break
                if obj.get("error") is not None:
                    stream_error = format_stream_error(obj["error"])
                    break
                if isinstance(obj.get("usage"), dict) and obj["usage"]:
                    usage = obj["usage"]
                if isinstance(obj.get("timings"), dict) and obj["timings"]:
                    timings = obj["timings"]
                raw_choices = obj.get("choices")
                if raw_choices is not None and not isinstance(raw_choices, list):
                    stream_error = f"malformed SSE payload: choices must be list, got {type(raw_choices).__name__}"
                    break
                if raw_choices:
                    c0 = raw_choices[0]
                    if not isinstance(c0, dict):
                        stream_error = f"malformed SSE payload: choice must be object, got {type(c0).__name__}"
                        break
                    if c0.get("finish_reason") is not None:
                        finish_reason = c0["finish_reason"]
                    raw_delta = c0.get("delta")
                    if raw_delta is not None and not isinstance(raw_delta, dict):
                        stream_error = f"malformed SSE payload: delta must be object, got {type(raw_delta).__name__}"
                        break
                    delta = raw_delta or {}
                    raw_content = delta.get("content")
                    raw_reasoning = delta.get("reasoning_content")
                    if raw_content is not None and not isinstance(raw_content, str):
                        stream_error = f"malformed SSE payload: delta.content must be string, got {type(raw_content).__name__}"
                        break
                    if raw_reasoning is not None and not isinstance(raw_reasoning, str):
                        stream_error = (
                            f"malformed SSE payload: delta.reasoning_content must be string, "
                            f"got {type(raw_reasoning).__name__}"
                        )
                        break
                    content_piece = raw_content or ""
                    reasoning_piece = raw_reasoning or ""
                    if content_piece or reasoning_piece:
                        now = time.monotonic()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        chunk_ts.append(now)
                        if content_piece:
                            content_chunks.append(content_piece)
                        if reasoning_piece:
                            reasoning_chunks.append(reasoning_piece)
    except urllib.error.HTTPError as exc:
        err_body = read_http_error_body(exc)
        stream_error = f"HTTP {exc.code}: {err_body}"
    except (http.client.HTTPException, urllib.error.URLError, OSError, TimeoutError) as exc:
        stream_error = f"transport error: {type(exc).__name__}: {exc}"

    t1 = time.monotonic()
    raw_pred_n = timings.get("predicted_n")
    if raw_pred_n is None:
        raw_pred_n = usage.get("completion_tokens")
    parsed_pred_n = _parse_int_field(raw_pred_n)
    has_output = bool(content_chunks or reasoning_chunks)
    if stream_error is None and not (saw_done or finish_reason is not None):
        stream_error = "truncated stream: EOF before terminal completion"
    if stream_error is None and raw_pred_n is None:
        stream_error = "missing token accounting: no timings.predicted_n or usage.completion_tokens"
    if stream_error is None and parsed_pred_n is None:
        stream_error = f"invalid token accounting: malformed completion token count {raw_pred_n!r}"
    if stream_error is None:
        acct_err = _check_accounting_fields(timings, usage)
        if acct_err is not None:
            stream_error = acct_err
    if stream_error is None and not has_output:
        stream_error = "empty reply: no assistant content or reasoning_content delivered"
    if stream_error is None and parsed_pred_n <= 0:
        stream_error = "invalid token accounting: non-positive completion token count"
    if stream_error is None and finish_reason == "length" and parsed_pred_n < max_tokens:
        stream_error = (
            f"short length-terminated generation: finish_reason=length with predicted {parsed_pred_n} "
            f"< max_tokens {max_tokens}"
        )

    completed = stream_error is None
    pred_n = parsed_pred_n if parsed_pred_n is not None else 0
    assistant_text = "".join(content_chunks) if completed else ""
    assistant_reasoning = "".join(reasoning_chunks) if completed else ""
    inter_chunk_ms = [(chunk_ts[i] - chunk_ts[i - 1]) * 1000.0 for i in range(1, len(chunk_ts))]
    prompt_n, cache_n, prompt_tokens_total = extract_prompt_cache_counts(timings, usage)
    pred_ms = _parse_float_field(timings.get("predicted_ms")) or 0.0
    if completed:
        prompt_tok_s, srv_prompt_ms = server_prompt_rate(timings, prompt_n)
    else:
        prompt_tok_s, srv_prompt_ms = None, None
    prompt_ms = srv_prompt_ms if srv_prompt_ms is not None else 0.0
    ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else (t1 - t0) * 1000.0
    decode_tokens = max(0, pred_n - 1) if (completed and pred_n >= 2) else 0
    if completed:
        server_tok_s, server_decode_s = server_decode_rate(timings, pred_n)
    else:
        server_tok_s, server_decode_s = None, 0.0
    anchor = t_last if t_last is not None else t1
    if completed and decode_tokens > 0 and server_decode_s > 0:
        decode_start = anchor - server_decode_s
        decode_end = anchor
    else:
        decode_start = None
        decode_end = None
    stream_tok_s = round(server_tok_s, 2) if server_tok_s is not None else None
    display_text = assistant_text or assistant_reasoning
    return {
        "completed": completed,
        "error": stream_error,
        "finish_reason": finish_reason,
        "saw_done": saw_done,
        "wall_s": round(t1 - t0, 3),
        "decode_s": round(server_decode_s, 3),
        "decode_tokens": decode_tokens,
        "ttft_ms": round(ttft_ms, 1),
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "prompt_tokens_total": prompt_tokens_total,
        "total_ctx_n": prompt_tokens_total,
        "predicted_n": pred_n,
        "prompt_ms": round(prompt_ms, 1),
        "prompt_tok_s": round(prompt_tok_s, 1) if prompt_tok_s is not None else None,
        "predicted_ms": round(pred_ms, 1),
        "server_tok_s": stream_tok_s,
        "stream_tok_s": stream_tok_s,
        "icl_p50_ms": round(pct(inter_chunk_ms, 50), 2),
        "icl_p95_ms": round(pct(inter_chunk_ms, 95), 2),
        "icl_p99_ms": round(pct(inter_chunk_ms, 99), 2),
        "max_gap_ms": round(max(inter_chunk_ms), 2) if inter_chunk_ms else 0.0,
        "assistant_text": assistant_text,
        "assistant_reasoning": assistant_reasoning,
        "text_tail": display_text[-80:],
        "_inter_chunk_ms": inter_chunk_ms,
        "_prompt_ms": srv_prompt_ms,
        "_t_first": t_first,
        "_t_last": t_last,
        "_decode_start": decode_start,
        "_decode_end": decode_end,
        "_t_end": t1,
    }


def run_wave(url: str, model: str, convs: list[list[dict]], max_tokens: int,
             temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0,
             min_p: float = 0.0, seed: int = 42, seed_stride: int = 100) -> tuple[float, list[dict]]:
    if not convs:
        return 0.0, []
    t0 = time.monotonic()
    results = [None] * len(convs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(convs)) as ex:
        futs = {
            ex.submit(
                stream_chat, url, model, msgs, max_tokens,
                temperature, top_p, top_k, min_p, seed + i * seed_stride,
            ): i
            for i, msgs in enumerate(convs)
        }
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            results[i] = fut.result()
    wall = time.monotonic() - t0
    return wall, results


def strip_private(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]


def run_point(args, n: int, shared_k: int, unique_k: int, tag_suffix: str = "") -> dict:
    # Fresh per-run nonce guarantees Turn 0 is cold across repeat invocations while Turn 1 still reuses Turn 0 KV.
    run_id = getattr(args, "run_id", None) or uuid.uuid4().hex[:8]
    shared_tag = f"shared_repo_{run_id}{tag_suffix}"
    shared_blob = make_code_blob(shared_tag, shared_k * 1024)
    print(f"Preparing {n} sessions (run_id={run_id}): shared~{shared_k}K + unique~{unique_k}K...", flush=True)

    convs = []
    sess_tags = []
    for i in range(n):
        sess_tag = f"sess_{run_id}{tag_suffix}_{i:02d}"
        sess_tags.append(sess_tag)
        uniq_blob = make_code_blob(sess_tag, unique_k * 1024)
        sys_msg = (
            f"You are a concise code reviewer analyzing a Python codebase (run {run_id})."
            if shared_k > 0
            else f"You are a concise code reviewer analyzing a Python codebase (run {run_id}, session {sess_tag})."
        )
        user_msg = (
            shared_blob
            + "\n"
            + uniq_blob
            + f"\nSummarize the main function pattern in {sess_tag} in one short sentence."
        )
        convs.append([
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ])

    r0 = [None] * n
    m0_before = scrape_spec_metrics(args.url)
    t0_start = time.monotonic()
    seed_t0 = None
    wave_b_t0 = None
    wave_t0 = None
    if shared_k > 0 and n > 1:
        print(f"=== Turn 0a: seed shared ~{shared_k}K prefix on session 0 ===", flush=True)
        seed_t0 = time.monotonic()
        r0[0] = stream_chat(
            args.url, args.model, convs[0], args.turn0_tokens,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
            min_p=args.min_p, seed=args.seed,
        )
        print(f"Seed sess0: wall={r0[0]['wall_s']}s ctx={r0[0]['total_ctx_n']} prompt={r0[0]['prompt_n']} cache={r0[0]['cache_n']} stream={r0[0]['stream_tok_s']} tok/s", flush=True)
        print(f"=== Turn 0b: wave remaining {n - 1} sessions (prefix-copy + unique ~{unique_k}K) ===", flush=True)
        wave_b_t0 = time.monotonic()
        _, rest = run_wave(
            args.url, args.model, convs[1:], args.turn0_tokens,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
            min_p=args.min_p, seed=args.seed + 100,
        )
        for idx, res in enumerate(rest, start=1):
            r0[idx] = res
    else:
        print(f"=== Turn 0: cold prefill c={n} (total ~{shared_k + unique_k}K, shared ~{shared_k}K + unique ~{unique_k}K) ===", flush=True)
        wave_t0 = time.monotonic()
        _, r0 = run_wave(
            args.url, args.model, convs, args.turn0_tokens,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
            min_p=args.min_p, seed=args.seed,
        )
    w0 = time.monotonic() - t0_start
    m0_after = scrape_spec_metrics(args.url)

    ok0 = [x for x in r0 if x["completed"]]
    err0 = [{"session": i, "error": x["error"]} for i, x in enumerate(r0) if not x["completed"]]
    p0_vals = [x["prompt_n"] for x in ok0 if x["prompt_n"] is not None]
    c0_vals = [x["cache_n"] for x in ok0 if x["cache_n"] is not None]
    ctx0_vals = [x["total_ctx_n"] for x in ok0 if x["total_ctx_n"] is not None]
    tot_p0 = sum(p0_vals) if (ok0 and len(p0_vals) == len(ok0)) else (0 if not ok0 else None)
    tot_c0 = sum(c0_vals) if (ok0 and len(c0_vals) == len(ok0)) else (0 if not ok0 else None)
    tot_g0 = sum(x["predicted_n"] for x in ok0)
    med_ctx0 = int(statistics.median(ctx0_vals)) if (ok0 and len(ctx0_vals) == len(ok0)) else (0 if not ok0 else None)
    e2e_turn0_input = round(tot_p0 / w0, 1) if (ok0 and tot_p0 is not None and w0 > 0) else (0.0 if not ok0 else None)
    p0_rates = [x["prompt_tok_s"] for x in ok0 if x.get("prompt_tok_s") is not None]
    med_prompt_tok_s = (
        round(statistics.median(p0_rates), 1)
        if (ok0 and len(p0_rates) == len(ok0))
        else (0.0 if not ok0 else None)
    )
    if not ok0:
        prefill_span_s = 0.0
        agg_prefill_0 = 0.0
    else:
        if shared_k > 0 and n > 1:
            # Wave-wall prefill span ending at first-token delivery for Turn 0a + Turn 0b (excludes decode tails).
            if r0[0]["completed"]:
                span_a = (r0[0]["_t_first"] - seed_t0) if r0[0].get("_t_first") is not None else None
            else:
                span_a = 0.0
            rest_ok = [x for x in r0[1:] if x["completed"]]
            if not rest_ok:
                span_b = 0.0
            elif all(x.get("_t_first") is not None for x in rest_ok):
                span_b = max(x["_t_first"] for x in rest_ok) - wave_b_t0
            else:
                span_b = None
            prefill_span_s = (max(0.0, span_a) + max(0.0, span_b)) if (span_a is not None and span_b is not None) else None
        elif all(x.get("_t_first") is not None for x in ok0):
            prefill_span_s = max(0.0, max(x["_t_first"] for x in ok0) - wave_t0)
        else:
            prefill_span_s = None
        agg_prefill_0 = (
            round(tot_p0 / prefill_span_s, 1)
            if (tot_p0 is not None and prefill_span_s is not None and prefill_span_s > 0)
            else None
        )
    prefill_span_out = round(prefill_span_s, 3) if prefill_span_s is not None else None
    icls0 = [v for x in ok0 for v in x["_inter_chunk_ms"]]
    prefill_label = f"{agg_prefill_0:.1f}" if agg_prefill_0 is not None else "n/a"
    e2e_label = f"{e2e_turn0_input:.1f}" if e2e_turn0_input is not None else "n/a"
    print(
        f"Turn 0 total: wall={w0:.2f}s ok={len(ok0)}/{n} med_ctx={med_ctx0} prompt_tok={tot_p0} "
        f"cache_tok={tot_c0} prefill_agg={prefill_label} e2e_input={e2e_label} tok/s",
        flush=True,
    )

    turn1_indices = []
    turn1_convs = []
    for i in range(n):
        if not r0[i]["completed"]:
            continue
        convs[i].append(build_assistant_turn(r0[i]))
        convs[i].append({
            "role": "user",
            "content": (
                f"Now write a short Python unit test for process_{sess_tags[i]}_0 checking both accepted and rejected "
                f"branches and verifying the checksum calculation step by step."
            ),
        })
        turn1_indices.append(i)
        turn1_convs.append(convs[i])

    ctx_label = f"~{med_ctx0 // 1024}K" if med_ctx0 is not None else "unknown"
    print(f"=== Turn 1: concurrent decode at {ctx_label} context ({args.turn1_tokens} tok, c={len(turn1_convs)}/{n}) ===", flush=True)
    m1_before = scrape_spec_metrics(args.url)
    w1, r1_active = run_wave(
        args.url, args.model, turn1_convs, args.turn1_tokens,
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        min_p=args.min_p, seed=args.seed + 1,
    )
    m1_after = scrape_spec_metrics(args.url)

    r1 = []
    active_by_idx = dict(zip(turn1_indices, r1_active))
    for i in range(n):
        if i in active_by_idx:
            r1.append(active_by_idx[i])
        else:
            r1.append({
                "completed": False,
                "error": f"skipped: turn0 failed ({r0[i]['error']})",
                "finish_reason": None,
                "saw_done": False,
                "wall_s": 0.0,
                "decode_s": 0.0,
                "decode_tokens": 0,
                "ttft_ms": 0.0,
                "prompt_n": None,
                "cache_n": None,
                "prompt_tokens_total": None,
                "total_ctx_n": None,
                "predicted_n": 0,
                "prompt_ms": 0.0,
                "prompt_tok_s": None,
                "predicted_ms": 0.0,
                "server_tok_s": None,
                "stream_tok_s": None,
                "icl_p50_ms": 0.0,
                "icl_p95_ms": 0.0,
                "icl_p99_ms": 0.0,
                "max_gap_ms": 0.0,
                "assistant_text": "",
                "assistant_reasoning": "",
                "text_tail": "",
                "_inter_chunk_ms": [],
                "_prompt_ms": None,
                "_t_first": None,
                "_t_last": None,
                "_decode_start": None,
                "_decode_end": None,
                "_t_end": 0.0,
            })

    ok1 = [x for x in r1 if x["completed"]]
    err1 = [{"session": i, "error": x["error"]} for i, x in enumerate(r1) if not x["completed"]]
    tot_g1 = sum(x["predicted_n"] for x in ok1)
    p1_vals = [x["prompt_n"] for x in ok1 if x["prompt_n"] is not None]
    c1_vals = [x["cache_n"] for x in ok1 if x["cache_n"] is not None]
    ctx1_vals = [x["total_ctx_n"] for x in ok1 if x["total_ctx_n"] is not None]
    tot_p1 = sum(p1_vals) if (ok1 and len(p1_vals) == len(ok1)) else (0 if not ok1 else None)
    tot_c1 = sum(c1_vals) if (ok1 and len(c1_vals) == len(ok1)) else (0 if not ok1 else None)
    med_ctx1 = int(statistics.median(ctx1_vals)) if (ok1 and len(ctx1_vals) == len(ok1)) else (0 if not ok1 else None)
    cache_hit_pct1 = (
        round(100.0 * tot_c1 / max(1, tot_c1 + tot_p1), 2)
        if (ok1 and tot_c1 is not None and tot_p1 is not None)
        else (0.0 if not ok1 else None)
    )
    med_ttft1 = statistics.median(x["ttft_ms"] for x in ok1) if ok1 else 0.0
    icls1 = [v for x in ok1 for v in x["_inter_chunk_ms"]]
    decode1 = compute_decode_metrics(r1, w1)
    return {
        "run_id": run_id,
        "concurrency": n,
        "context_k": shared_k + unique_k,
        "shared_k": shared_k,
        "unique_k": unique_k,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "seed": args.seed,
        },
        "turn0": {
            "completed_sessions": len(ok0),
            "error_sessions": len(err0),
            "errors": err0,
            "wall_s": round(w0, 2),
            "prefill_span_s": prefill_span_out,
            "median_ctx_tokens": med_ctx0,
            "total_prompt_tokens": tot_p0,
            "total_cache_tokens": tot_c0,
            "total_predicted_tokens": tot_g0,
            "e2e_turn0_input_tok_s": e2e_turn0_input,
            "agg_prefill_tok_s": agg_prefill_0,
            "median_prompt_tok_s": med_prompt_tok_s,
            "icl_p50_ms": round(pct(icls0, 50), 2),
            "icl_p95_ms": round(pct(icls0, 95), 2),
            "icl_p99_ms": round(pct(icls0, 99), 2),
            "spec_decode": diff_spec_metrics(m0_before, m0_after),
        },
        "turn1": {
            "completed_sessions": len(ok1),
            "error_sessions": len(err1),
            "errors": err1,
            "wall_s": round(w1, 2),
            "median_ctx_tokens": med_ctx1,
            "total_prompt_tokens": tot_p1,
            "total_cache_tokens": tot_c1,
            "cache_hit_pct": cache_hit_pct1,
            "total_predicted_tokens": tot_g1,
            **decode1,
            "median_ttft_ms": round(med_ttft1, 1),
            "icl_p50_ms": round(pct(icls1, 50), 2),
            "icl_p95_ms": round(pct(icls1, 95), 2),
            "icl_p99_ms": round(pct(icls1, 99), 2),
            "spec_decode": diff_spec_metrics(m1_before, m1_after),
        },
        "turn0_sessions": strip_private(r0),
        "turn1_sessions": strip_private(r1),
    }


def parse_args(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=23)
    ap.add_argument("--levels", default=None, help="Comma-separated concurrency levels to sweep (e.g. 1,8,23)")
    ap.add_argument("--contexts", default=None, help="Comma-separated context sizes in K tokens to sweep (e.g. 64,128,240)")
    ap.add_argument("--shared-k", type=int, default=240, help="Approx shared repo prefix tokens (x1024)")
    ap.add_argument("--unique-k", type=int, default=4, help="Approx unique per-session tokens (x1024)")
    ap.add_argument("--turn0-tokens", type=int, default=16)
    ap.add_argument("--turn1-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-id", default=None, help="Optional run nonce for prompt tags (default: fresh random id per run)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if (args.concurrency < 1 or args.shared_k < 0 or args.unique_k < 0 or
            (args.contexts is None and args.shared_k + args.unique_k < 1) or
            args.turn0_tokens < 1 or args.turn1_tokens < 1 or
            args.temperature < 0 or not 0.0 < args.top_p <= 1.0 or
            args.top_k < 0 or not 0.0 <= args.min_p <= 1.0):
        ap.error("invalid concurrency, context, token, or sampling parameter")
    try:
        args.plan = build_sweep_plan(args.concurrency, args.shared_k, args.unique_k, args.levels, args.contexts)
    except ValueError as exc:
        ap.error(str(exc))
    return args


def main() -> int:
    args = parse_args()
    is_sweep = args.levels is not None or args.contexts is not None
    runs = []
    for idx, pt in enumerate(args.plan):
        tag_suffix = f"_r{idx}" if is_sweep else ""
        summary = run_point(args, pt["concurrency"], pt["shared_k"], pt["unique_k"], tag_suffix=tag_suffix)
        runs.append(summary)
        print(json.dumps(summary["turn1"], indent=2), flush=True)

    output = (
        {
            "sampling": runs[0]["sampling"],
            "levels": sorted({pt["concurrency"] for pt in args.plan}),
            "contexts": sorted({pt["context_k"] for pt in args.plan}),
            "runs": runs,
        }
        if is_sweep
        else runs[0]
    )
    Path(args.out).write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    has_errors = any(r["turn0"]["error_sessions"] > 0 or r["turn1"]["error_sessions"] > 0 for r in runs)
    return 1 if has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
