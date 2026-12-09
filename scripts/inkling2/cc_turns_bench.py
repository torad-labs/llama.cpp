#!/usr/bin/env python3
"""Real Claude Code multi-turn benchmark against a running Inkling 2 llama-server.

Replays real Claude Code 2.1.258 sessions (real system prompt, 25 real tool schemas,
and multi-turn user/assistant/tool message progressions) over /v1/chat/completions
with streaming enabled so we measure real TTFT, KV prefix-cache hits, per-stream
decode speed, aggregate delivered tok/s, SSE inter-chunk p50/p95/p99 latency, and
tool-call validity across concurrency levels (e.g. 1, 4, 8, 23 sessions).
"""
import argparse
import concurrent.futures
from decimal import Decimal, InvalidOperation
import http.client
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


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

TIMING_ESTIMATE_NOTE = "intervals reconstructed from client completion anchor minus server predicted_ms"

WORKLOAD_PRESETS = {
    "warm23": {"levels": "23", "turns": 4, "max_tokens": 256, "ignore_eos": False, "cache_prompt": True, "warmup": True},
    "c8-fixed": {"levels": "8", "turns": 4, "max_tokens": 256, "ignore_eos": True, "cache_prompt": True, "warmup": False},
    "c1": {"levels": "1", "turns": 4, "max_tokens": 256, "ignore_eos": False, "cache_prompt": True, "warmup": False},
    "c1-fixed": {"levels": "1", "turns": 4, "max_tokens": 256, "ignore_eos": True, "cache_prompt": True, "warmup": False},
    "c8": {"levels": "8", "turns": 4, "max_tokens": 256, "ignore_eos": False, "cache_prompt": True, "warmup": False},
    "c23": {"levels": "23", "turns": 4, "max_tokens": 256, "ignore_eos": False, "cache_prompt": True, "warmup": False},
    "c23-fixed": {"levels": "23", "turns": 4, "max_tokens": 256, "ignore_eos": True, "cache_prompt": True, "warmup": False},
}

SYNTHETIC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a repository source file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run unit tests for a module.",
            "parameters": {
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
            },
        },
    },
]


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


def _system_content_key(content):
    if content is None:
        return ("none", "")
    if isinstance(content, str):
        return ("str", content)
    return ("json", json.dumps(content, sort_keys=True, separators=(",", ":")))


def _prepend_shared_prefix(content, shared_prefix):
    if content is None or content == "":
        return shared_prefix
    if isinstance(content, str):
        return shared_prefix + "\n\n" + content
    if isinstance(content, list):
        parts = [dict(p) if isinstance(p, dict) else p for p in content]
        if (parts and isinstance(parts[0], dict)
                and parts[0].get("type") in ("text", "input_text", None)
                and isinstance(parts[0].get("text"), str)):
            parts[0]["text"] = shared_prefix + "\n\n" + parts[0]["text"]
        elif parts and isinstance(parts[0], str):
            parts[0] = shared_prefix + "\n\n" + parts[0]
        else:
            parts.insert(0, {"type": "text", "text": shared_prefix})
        return parts
    return shared_prefix + "\n\n" + str(content)


def pad_session_cuts(cuts, shared_prefix, cache=None):
    """Prepend shared_prefix before any per-session system tail, deduplicating padded system dicts."""
    if not shared_prefix:
        return cuts
    if cache is None:
        cache = {}
    bare_sys = cache.setdefault(("bare", ""), {"role": "system", "content": shared_prefix})
    padded = []
    for prefix in cuts:
        msgs = list(prefix)
        if msgs and msgs[0].get("role") == "system":
            orig_content = msgs[0].get("content")
            key = _system_content_key(orig_content)
            sys_msg = cache.get(key)
            if sys_msg is None:
                sys_msg = {**msgs[0], "content": _prepend_shared_prefix(orig_content, shared_prefix)}
                cache[key] = sys_msg
            msgs[0] = sys_msg
        else:
            msgs.insert(0, bare_sys)
        padded.append(msgs)
    return padded


def build_synthetic_sessions(count, turns=4):
    """Build deterministic multi-turn coding sessions when --workload runs without a sessions file."""
    shared_sys = (
        "You are a coding assistant working in a Python repository. "
        "Use tools to inspect code and write minimal verified fixes."
    )
    sessions = []
    for i in range(count):
        msgs = [
            {"role": "system", "content": f"{shared_sys}\nSession tag: synth-{i:03d}"},
            {"role": "user", "content": f"Inspect module_{i:02d}.py and fix the shard checksum handling."},
        ]
        cuts = [list(msgs)]
        for t in range(1, turns):
            cid = f"call_{i}_{t}"
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": cid,
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/module_{i:02d}_{t}.py"})},
                }],
            })
            msgs.append({
                "role": "tool",
                "tool_call_id": cid,
                "name": "read_file",
                "content": f"# module_{i:02d}_{t}.py\n" + SHARED_CODE_BLOCK,
            })
            msgs.append({"role": "user", "content": f"Continue turn {t} for module_{i:02d}: explain the next edit."})
            cuts.append(list(msgs))
        sessions.append({
            "task_id": f"synth-{i:03d}",
            "cuts": cuts,
            "tools": SYNTHETIC_TOOLS,
        })
    return sessions


def normalize_messages(raw_msgs):
    """Normalize SWE-smith Claude Code traces to strict OpenAI /v1/chat/completions schema."""
    out = []
    id_to_name = {}
    pending_calls = []
    for idx, m in enumerate(raw_msgs):
        role = m.get("role")
        if role == "assistant":
            nm = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning_content"):
                nm["reasoning_content"] = m["reasoning_content"]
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
                    if name:
                        id_to_name[cid] = name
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
            matched_id = False
            if cid:
                # Match by tool_call_id first so out-of-order parallel tool results keep exact names.
                if cid in id_to_name:
                    matched_id = True
                    if not name:
                        name = id_to_name[cid]
                for k, (p_cid, p_name) in enumerate(pending_calls):
                    if p_cid == cid:
                        matched_id = True
                        if not name:
                            name = p_name
                        pending_calls.pop(k)
                        break
            if not matched_id and pending_calls:
                # Missing or unmatched tool_call_id: overwrite both id and name from the popped call.
                p_cid, p_name = pending_calls.pop(0)
                cid = p_cid
                name = p_name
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


def declared_tool_schemas(tools):
    schemas = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if isinstance(name, str) and name.strip():
            params = fn.get("parameters")
            schemas[name.strip()] = params if isinstance(params, dict) else {}
    return schemas


def declared_tool_names(tools):
    return set(declared_tool_schemas(tools))


def _matches_single_json_type(value, expected):
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _matches_json_type(value, expected):
    if expected is None:
        return True
    if isinstance(expected, list):
        return any(_matches_single_json_type(value, item) for item in expected)
    if isinstance(expected, str):
        return _matches_single_json_type(value, expected)
    return True


def _json_equal(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return a == b


def _is_json_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_nonneg_int(val):
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _matches_enum(value, enum_vals):
    return any(_json_equal(value, cand) for cand in enum_vals)


def _resolve_json_ref(ref, root_schema):
    """Resolve a local RFC 6901 JSON Pointer ($ref) against root_schema; return None if unresolved or external."""
    if not isinstance(ref, str) or not isinstance(root_schema, dict):
        return None
    if ref == "#":
        return root_schema
    if not ref.startswith("#/"):
        return None
    cur = root_schema
    for raw_part in ref[2:].split("/"):
        part = urllib.parse.unquote(raw_part).replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list):
            idx = _parse_int_field(part)
            if idx is None or idx < 0 or idx >= len(cur):
                return None
            cur = cur[idx]
        else:
            return None
    return cur if isinstance(cur, (dict, bool)) else None


def _validate_json_value(value, schema, root_schema=None, seen_refs=None):
    if root_schema is None:
        root_schema = schema if isinstance(schema, dict) else {}
    if seen_refs is None:
        seen_refs = frozenset()
    if isinstance(schema, bool):
        return schema
    if not isinstance(schema, dict) or not schema:
        return True
    if "$ref" in schema:
        ref = schema["$ref"]
        if not isinstance(ref, str) or ref in seen_refs:
            return False
        target = _resolve_json_ref(ref, root_schema)
        if target is None:
            return False
        if not _validate_json_value(value, target, root_schema=root_schema, seen_refs=seen_refs | {ref}):
            return False
    if "type" in schema and not _matches_json_type(value, schema["type"]):
        return False
    if "const" in schema and not _json_equal(value, schema["const"]):
        return False
    if "enum" in schema and isinstance(schema["enum"], list):
        if not _matches_enum(value, schema["enum"]):
            return False
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        subs = [sub for sub in schema["anyOf"] if isinstance(sub, (dict, bool))]
        if subs and not any(_validate_json_value(value, sub, root_schema=root_schema, seen_refs=seen_refs) for sub in subs):
            return False
    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        subs = [sub for sub in schema["oneOf"] if isinstance(sub, (dict, bool))]
        if subs and sum(1 for sub in subs if _validate_json_value(value, sub, root_schema=root_schema, seen_refs=seen_refs)) != 1:
            return False
    if "allOf" in schema and isinstance(schema["allOf"], list):
        subs = [sub for sub in schema["allOf"] if isinstance(sub, (dict, bool))]
        if subs and not all(_validate_json_value(value, sub, root_schema=root_schema, seen_refs=seen_refs) for sub in subs):
            return False
    if _is_json_number(value):
        if _is_json_number(schema.get("minimum")) and value < schema["minimum"]:
            return False
        if _is_json_number(schema.get("maximum")) and value > schema["maximum"]:
            return False
        ex_min = schema.get("exclusiveMinimum")
        if _is_json_number(ex_min) and value <= ex_min:
            return False
        if ex_min is True and _is_json_number(schema.get("minimum")) and value <= schema["minimum"]:
            return False
        ex_max = schema.get("exclusiveMaximum")
        if _is_json_number(ex_max) and value >= ex_max:
            return False
        if ex_max is True and _is_json_number(schema.get("maximum")) and value >= schema["maximum"]:
            return False
        mult = schema.get("multipleOf")
        if _is_json_number(mult) and mult > 0:
            try:
                if Decimal(str(value)) % Decimal(str(mult)) != 0:
                    return False
            except InvalidOperation:
                return False
    elif isinstance(value, str):
        if _is_nonneg_int(schema.get("minLength")) and len(value) < schema["minLength"]:
            return False
        if _is_nonneg_int(schema.get("maxLength")) and len(value) > schema["maxLength"]:
            return False
        pat = schema.get("pattern")
        if isinstance(pat, str):
            try:
                if re.search(pat, value) is None:
                    return False
            except re.error:
                pass
    elif isinstance(value, dict):
        if _is_nonneg_int(schema.get("minProperties")) and len(value) < schema["minProperties"]:
            return False
        if _is_nonneg_int(schema.get("maxProperties")) and len(value) > schema["maxProperties"]:
            return False
        required = schema.get("required")
        if isinstance(required, list):
            for field in required:
                if isinstance(field, str) and field not in value:
                    return False
        props = schema.get("properties")
        props_dict = props if isinstance(props, dict) else {}
        addl = schema.get("additionalProperties", True)
        for field, prop_val in value.items():
            if field in props_dict:
                prop_schema = props_dict[field]
                if isinstance(prop_schema, (dict, bool)) and not _validate_json_value(
                    prop_val, prop_schema, root_schema=root_schema, seen_refs=frozenset()
                ):
                    return False
            elif addl is False:
                return False
            elif isinstance(addl, (dict, bool)):
                if not _validate_json_value(prop_val, addl, root_schema=root_schema, seen_refs=frozenset()):
                    return False
    elif isinstance(value, list):
        if _is_nonneg_int(schema.get("minItems")) and len(value) < schema["minItems"]:
            return False
        if _is_nonneg_int(schema.get("maxItems")) and len(value) > schema["maxItems"]:
            return False
        if schema.get("uniqueItems") is True:
            for i in range(len(value)):
                for j in range(i + 1, len(value)):
                    if _json_equal(value[i], value[j]):
                        return False
        prefix_items = schema.get("prefixItems")
        items = schema.get("items")
        if isinstance(prefix_items, list):
            for idx, item_val in enumerate(value):
                if idx < len(prefix_items):
                    sub = prefix_items[idx]
                    if isinstance(sub, (dict, bool)) and not _validate_json_value(
                        item_val, sub, root_schema=root_schema, seen_refs=frozenset()
                    ):
                        return False
                elif isinstance(items, (dict, bool)):
                    if not _validate_json_value(item_val, items, root_schema=root_schema, seen_refs=frozenset()):
                        return False
        elif isinstance(items, (dict, bool)):
            for item_val in value:
                if not _validate_json_value(item_val, items, root_schema=root_schema, seen_refs=frozenset()):
                    return False
        elif isinstance(items, list):
            for idx, item_val in enumerate(value):
                if idx < len(items) and isinstance(items[idx], (dict, bool)):
                    if not _validate_json_value(item_val, items[idx], root_schema=root_schema, seen_refs=frozenset()):
                        return False
    return True


def _validate_tool_args(parsed, schema):
    return _validate_json_value(parsed, schema, root_schema=schema, seen_refs=frozenset())


def validate_tool_calls(tool_calls, tools):
    """Validate streamed tool calls against declared JSON schemas, required fields, types, and enums."""
    schemas = declared_tool_schemas(tools)
    valid = 0
    invalid = 0
    for tc in tool_calls.values():
        name = (tc.get("name") or "").strip()
        if not name:
            invalid += 1
            continue
        if tools is not None and name not in schemas:
            invalid += 1
            continue
        raw_args = tc.get("arguments")
        if raw_args is None or raw_args == "":
            parsed = {}
        else:
            try:
                parsed = json.loads(raw_args)
            except (TypeError, json.JSONDecodeError):
                invalid += 1
                continue
        if not isinstance(parsed, dict):
            invalid += 1
            continue
        if tools is not None and not _validate_tool_args(parsed, schemas[name]):
            invalid += 1
            continue
        valid += 1
    return valid, invalid


def format_stream_error(err):
    if isinstance(err, dict):
        msg = err.get("message")
        if msg:
            return f"stream error: {msg}"
        return "stream error: " + json.dumps(err, separators=(",", ":"))
    return f"stream error: {err}"


def read_http_error_body(exc, limit=4096):
    try:
        return exc.read(limit).decode("utf-8", errors="replace")
    except Exception as read_exc:
        return f"<error body unreadable: {type(read_exc).__name__}: {read_exc}>"
    finally:
        try:
            exc.close()
        except Exception:
            pass


def _parse_int_field(val):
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


def _parse_float_field(val):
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


def server_decode_rate(timings, pred_n):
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


def _check_accounting_fields(timings, usage):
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
    ):
        if raw is None:
            continue
        parsed_f = _parse_float_field(raw)
        if parsed_f is None or parsed_f < 0:
            return f"invalid token accounting: malformed {label}={raw!r}"
    return None


def extract_prompt_cache_counts(timings, usage):
    """Return (prompt_n, cache_n, prompt_tokens_total) from timings or OpenAI usage; None when unavailable."""
    raw_cache = timings.get("cache_n")
    if raw_cache is None:
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            raw_cache = details.get("cached_tokens")
    cache_n = _parse_int_field(raw_cache)

    raw_prompt = timings.get("prompt_n")
    raw_usage_prompt = usage.get("prompt_tokens")
    parsed_prompt = _parse_int_field(raw_prompt)
    parsed_usage_prompt = _parse_int_field(raw_usage_prompt)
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


def send_turn(url, model, messages, tools, max_tokens, seed, temperature=1.0, top_p=1.0,
              top_k=0, min_p=0.0, ignore_eos=False, cache_prompt=True, allow_empty_reply=False):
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
    last_tok_t = None
    chunk_ts = []
    text_parts = []
    reasoning_parts = []
    tool_calls = {}
    timings = {}
    usage = {}
    finish_reason = None
    saw_done = False
    stream_error = None

    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    saw_done = True
                    break
                try:
                    ev = json.loads(body)
                except json.JSONDecodeError as exc:
                    stream_error = f"malformed SSE JSON: {exc}"
                    break
                if not isinstance(ev, dict):
                    stream_error = f"malformed SSE payload: expected JSON object, got {type(ev).__name__}"
                    break
                if ev.get("error") is not None:
                    stream_error = format_stream_error(ev["error"])
                    break
                now = time.monotonic()
                if isinstance(ev.get("timings"), dict) and ev["timings"]:
                    timings = ev["timings"]
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                raw_choices = ev.get("choices")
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
                    has_tok = False
                    content_piece = delta.get("content")
                    if content_piece is not None:
                        if not isinstance(content_piece, str):
                            stream_error = f"malformed SSE payload: delta.content must be string, got {type(content_piece).__name__}"
                            break
                        if content_piece:
                            text_parts.append(content_piece)
                            has_tok = True
                    reasoning_piece = delta.get("reasoning_content")
                    if reasoning_piece is not None:
                        if not isinstance(reasoning_piece, str):
                            stream_error = (
                                f"malformed SSE payload: delta.reasoning_content must be string, "
                                f"got {type(reasoning_piece).__name__}"
                            )
                            break
                        if reasoning_piece:
                            reasoning_parts.append(reasoning_piece)
                            has_tok = True
                    raw_tcs = delta.get("tool_calls")
                    if raw_tcs is not None:
                        if not isinstance(raw_tcs, list):
                            stream_error = f"malformed SSE payload: delta.tool_calls must be list, got {type(raw_tcs).__name__}"
                            break
                        if raw_tcs:
                            has_tok = True
                            for tc in raw_tcs:
                                if not isinstance(tc, dict):
                                    stream_error = f"malformed SSE payload: tool_call must be object, got {type(tc).__name__}"
                                    break
                                fn = tc.get("function")
                                if fn is not None and not isinstance(fn, dict):
                                    stream_error = f"malformed SSE payload: tool_call.function must be object, got {type(fn).__name__}"
                                    break
                                fn = fn or {}
                                fn_name = fn.get("name")
                                fn_args = fn.get("arguments")
                                if fn_name is not None and not isinstance(fn_name, str):
                                    stream_error = f"malformed SSE payload: tool_call.function.name must be string, got {type(fn_name).__name__}"
                                    break
                                if fn_args is not None and not isinstance(fn_args, str):
                                    stream_error = (
                                        f"malformed SSE payload: tool_call.function.arguments must be string, "
                                        f"got {type(fn_args).__name__}"
                                    )
                                    break
                                raw_idx = tc.get("index", 0)
                                idx = raw_idx if (isinstance(raw_idx, int) and not isinstance(raw_idx, bool)) else 0
                                entry = tool_calls.setdefault(idx, {"name": "", "arguments": ""})
                                if fn_name:
                                    entry["name"] += fn_name
                                if fn_args:
                                    entry["arguments"] += fn_args
                            if stream_error is not None:
                                break
                    if has_tok:
                        if first_tok_t is None:
                            first_tok_t = now
                        last_tok_t = now
                        chunk_ts.append(now)
    except urllib.error.HTTPError as exc:
        body = read_http_error_body(exc)
        stream_error = f"HTTP {exc.code} on /v1/chat/completions: {body}"
    except (http.client.HTTPException, urllib.error.URLError, OSError, TimeoutError) as exc:
        stream_error = f"transport error: {type(exc).__name__}: {exc}"

    t1 = time.monotonic()
    raw_pred_n = timings.get("predicted_n")
    if raw_pred_n is None:
        raw_pred_n = usage.get("completion_tokens")
    parsed_pred_n = _parse_int_field(raw_pred_n)
    has_output = bool(text_parts or reasoning_parts or tool_calls)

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
    if stream_error is None and not allow_empty_reply and not has_output:
        stream_error = "empty reply: no visible content, reasoning_content, or tool_calls delivered"
    if stream_error is None and (parsed_pred_n < 0 if allow_empty_reply else parsed_pred_n <= 0):
        stream_error = "invalid token accounting: non-positive completion token count"
    if stream_error is None and finish_reason == "length" and parsed_pred_n < max_tokens:
        stream_error = (
            f"short length-terminated generation: finish_reason=length with predicted {parsed_pred_n} "
            f"< max_tokens {max_tokens}"
        )
    if stream_error is None and ignore_eos and parsed_pred_n < max_tokens:
        stream_error = (
            f"short fixed-length generation: predicted {parsed_pred_n} < max_tokens {max_tokens} "
            f"with ignore_eos=True"
        )

    completed = stream_error is None
    pred_n = parsed_pred_n if parsed_pred_n is not None else 0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else (t1 - t0) * 1000.0
    decode_tokens = max(0, pred_n - 1) if (completed and pred_n >= 2) else 0
    if completed:
        server_pred_per_s, server_decode_s = server_decode_rate(timings, pred_n)
    else:
        server_pred_per_s, server_decode_s = None, 0.0
    anchor = last_tok_t if last_tok_t is not None else t1
    if completed and decode_tokens > 0 and server_decode_s > 0:
        decode_start = anchor - server_decode_s
        decode_end = anchor
    else:
        decode_start = None
        decode_end = None
    inter_chunk_ms = [(chunk_ts[i] - chunk_ts[i - 1]) * 1000.0 for i in range(1, len(chunk_ts))]

    prompt_n, cache_n, prompt_tokens_total = extract_prompt_cache_counts(timings, usage)
    pred_ms = _parse_float_field(timings.get("predicted_ms")) or 0.0
    prompt_ms = _parse_float_field(timings.get("prompt_ms")) or 0.0
    queue_ms = _parse_float_field(timings.get("queue_ms")) or 0.0
    start_wait_ms = _parse_float_field(timings.get("start_wait_ms")) or 0.0

    if completed:
        valid_tools, invalid_tools = validate_tool_calls(tool_calls, tools)
    else:
        valid_tools, invalid_tools = 0, len(tool_calls)

    return {
        "completed": completed,
        "error": stream_error,
        "saw_done": saw_done,
        "wall_s": t1 - t0,
        "decode_s": server_decode_s,
        "decode_tokens": decode_tokens,
        "decode_start": decode_start,
        "decode_end": decode_end,
        "ttft_ms": ttft_ms,
        "t_first": first_tok_t,
        "t_last": last_tok_t,
        "t_end": t1,
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "prompt_tokens_total": prompt_tokens_total,
        "total_ctx_n": prompt_tokens_total,
        "prompt_ms": prompt_ms,
        "queue_ms": queue_ms,
        "start_wait_ms": start_wait_ms,
        "predicted_n": pred_n,
        "predicted_ms": pred_ms,
        "server_predicted_per_s": server_pred_per_s,
        "predicted_per_s": server_pred_per_s,
        "inter_chunk_ms": inter_chunk_ms,
        "icl_p50_ms": round(pct(inter_chunk_ms, 50), 2),
        "icl_p95_ms": round(pct(inter_chunk_ms, 95), 2),
        "icl_p99_ms": round(pct(inter_chunk_ms, 99), 2),
        "finish_reason": finish_reason,
        "valid_tools": valid_tools,
        "invalid_tools": invalid_tools,
        "non_empty": completed and has_output,
    }


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def warmup_sessions(url, model, chosen, seed, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, cache_prompt=True):
    """Prime each session's Turn 0 KV prefix outside the timed measurement window."""
    if not chosen:
        return 0.0, 0, [], {}

    def warm_one(slot_idx, sess):
        r = send_turn(
            url, model, sess["cuts"][0], sess["tools"], 1, seed + slot_idx * 100 - 1,
            temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
            ignore_eos=False, cache_prompt=cache_prompt, allow_empty_reply=True,
        )
        return slot_idx, sess["task_id"], r

    t_warm = time.monotonic()
    warm_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(chosen)) as pool:
        futs = [pool.submit(warm_one, i, s) for i, s in enumerate(chosen)]
        for f in futs:
            warm_rows.append(f.result())
    warm_wall_s = time.monotonic() - t_warm
    warm_ok = sum(1 for _, _, r in warm_rows if r["completed"])
    warm_errs = [
        {"session_idx": idx, "task_id": tid, "error": r["error"]}
        for idx, tid, r in warm_rows if not r["completed"]
    ]
    warm_totals = {idx: r["prompt_tokens_total"] for idx, _, r in warm_rows if r["completed"]}
    return warm_wall_s, warm_ok, warm_errs, warm_totals


def run_level(url, model, sessions, concurrency, turns, max_tokens, stagger_s, seed,
              temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, ignore_eos=False,
              cache_prompt=True, warmup=False, level_tag=None):
    chosen = sessions[:concurrency]
    if warmup:
        warmup_wall_s, warmup_completed, warmup_errors, warm_totals = warmup_sessions(
            url, model, chosen, seed,
            temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
            cache_prompt=cache_prompt,
        )
    else:
        warmup_wall_s, warmup_completed, warmup_errors, warm_totals = 0.0, 0, [], {}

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
            if not r["completed"]:
                break
        return sess_rows

    t_start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(worker, i, s) for i, s in enumerate(chosen)]
        for f in futs:
            results.extend(f.result())
    wall_s = time.monotonic() - t_start

    ok_results = [r for r in results if r["completed"]]
    err_results = [
        {"session_idx": r["session_idx"], "turn_idx": r["turn_idx"], "task_id": r["task_id"], "error": r["error"]}
        for r in results if not r["completed"]
    ]
    turn0 = [r for r in ok_results if r["turn_idx"] == 0]
    later = [r for r in ok_results if r["turn_idx"] > 0]
    all_icls = [x for r in ok_results for x in r["inter_chunk_ms"]]

    total_pred = sum(r["predicted_n"] for r in ok_results)
    total_decode_tokens = sum(max(0, r["predicted_n"] - 1) for r in ok_results)
    prompt_vals = [r["prompt_n"] for r in ok_results if r["prompt_n"] is not None]
    cache_vals = [r["cache_n"] for r in ok_results if r["cache_n"] is not None]
    total_prompt = sum(prompt_vals) if (ok_results and len(prompt_vals) == len(ok_results)) else (0 if not ok_results else None)
    total_cache = sum(cache_vals) if (ok_results and len(cache_vals) == len(ok_results)) else (0 if not ok_results else None)
    turn0_cache_vals = [r["cache_n"] for r in turn0 if r["cache_n"] is not None]
    turn0_cached_tokens = (
        sum(turn0_cache_vals)
        if (turn0 and len(turn0_cache_vals) == len(turn0))
        else (0 if not turn0 else None)
    )
    if warmup and not warmup_errors:
        for r in turn0:
            warm_total = warm_totals.get(r["session_idx"])
            if warm_total is None:
                warm_total = r["prompt_tokens_total"]
            if warm_total is None or warm_total <= 0:
                warmup_errors.append({
                    "session_idx": r["session_idx"],
                    "task_id": r["task_id"],
                    "error": (
                        f"warmup_cache_miss: session {r['session_idx']} Turn 0 missing prompt total "
                        f"(cache_n={r['cache_n']!r}, warm_total={warm_total!r})"
                    ),
                })
                continue
            min_cached = max(1, warm_total - 4)
            if r["cache_n"] is None or r["prompt_n"] is None or r["cache_n"] < min_cached or r["prompt_n"] > 4:
                warmup_errors.append({
                    "session_idx": r["session_idx"],
                    "task_id": r["task_id"],
                    "error": (
                        f"warmup_cache_miss: session {r['session_idx']} Turn 0 reported "
                        f"cache_n={r['cache_n']!r}/{warm_total}, prompt_n={r['prompt_n']!r} "
                        f"(expected cache_n >= {min_cached} and prompt_n <= 4 after warmup)"
                    ),
                })
    per_stream_vals = [r["predicted_per_s"] for r in ok_results if r["predicted_per_s"] is not None]
    later_per_stream_vals = [r["predicted_per_s"] for r in later if r["predicted_per_s"] is not None]
    all_streams_timed = bool(ok_results) and len(per_stream_vals) == len(ok_results)
    later_streams_timed = bool(later) and len(later_per_stream_vals) == len(later)
    med_per_stream_tps = statistics.median(per_stream_vals) if all_streams_timed else None
    p10_per_stream_tps = pct(per_stream_vals, 10) if all_streams_timed else None
    later_per_stream_tps = statistics.median(later_per_stream_vals) if later_streams_timed else None
    later_p10_per_stream_tps = pct(later_per_stream_vals, 10) if later_streams_timed else None
    projected_later_tps = (later_per_stream_tps * concurrency) if later_per_stream_tps is not None else None
    for r in results:
        r["max_gap_ms"] = round(max(r["inter_chunk_ms"]), 2) if r["inter_chunk_ms"] else 0.0
        r["fixed_overhead_ms"] = round(max(0.0, r["ttft_ms"] - r["prompt_ms"]), 2)
        r["http_tok_overhead_ms"] = round(max(0.0, r["ttft_ms"] - r["prompt_ms"] - r["queue_ms"] - r["start_wait_ms"]), 2)
    max_gaps = [r["max_gap_ms"] for r in ok_results if r["max_gap_ms"] > 0]
    later_prompt_ms = [r["prompt_ms"] for r in later]
    later_fixed_ms = [r["fixed_overhead_ms"] for r in later]
    later_queue_ms = [r["queue_ms"] for r in later]
    later_start_wait_ms = [r["start_wait_ms"] for r in later]
    later_http_tok_ms = [r["http_tok_overhead_ms"] for r in later]
    overlap_s = None
    if ok_results:
        max_turn = max(r["turn_idx"] for r in ok_results)
        last_wave_all = [r for r in ok_results if r["turn_idx"] == max_turn]
        if all(r["predicted_per_s"] is not None for r in last_wave_all):
            multi = [r for r in last_wave_all if max(0, r["predicted_n"] - 1) > 0]
            if not multi:
                overlap_s = 0.0
            elif all(
                r["decode_start"] is not None and r["decode_end"] is not None and r["decode_end"] > r["decode_start"]
                for r in multi
            ):
                w0 = max(r["decode_start"] for r in multi)
                w1 = min(r["decode_end"] for r in multi)
                overlap_s = max(0.0, w1 - w0)

    later_est, later_decoding = estimated_decode(later)
    all_est, all_decoding = estimated_decode(ok_results)

    if later and all(r["cache_n"] is not None and r["prompt_n"] is not None for r in later):
        cache_hit_later = round(
            100.0 * sum(r["cache_n"] for r in later) / max(1, sum(r["cache_n"] + r["prompt_n"] for r in later)),
            1,
        )
    else:
        cache_hit_later = None
    summary = {
        "concurrency": concurrency,
        "level_tag": level_tag,
        "turns_per_session": turns,
        "warmup": warmup,
        "warmup_wall_s": round(warmup_wall_s, 2),
        "warmup_completed": warmup_completed,
        "warmup_errors": warmup_errors,
        "turn0_cached_tokens": turn0_cached_tokens,
        "total_turns": len(results),
        "completed_turns": len(ok_results),
        "completed_streams": len(ok_results),
        "timed_streams": len(per_stream_vals),
        "error_turns": len(err_results),
        "errors": err_results,
        "wall_s": round(wall_s, 2),
        "total_prompt_tokens": total_prompt,
        "total_cached_tokens": total_cache,
        "later_cache_hit_pct": cache_hit_later,
        "total_predicted_tokens": total_pred,
        "total_predicted_n": total_pred,
        "total_decode_tokens": total_decode_tokens,
        "end_to_end_decode_tok_s": round(total_pred / max(wall_s, 1e-6), 2),
        "median_per_stream_tok_s": round(med_per_stream_tps, 2) if med_per_stream_tps is not None else None,
        "p10_per_stream_tok_s": round(p10_per_stream_tps, 2) if p10_per_stream_tps is not None else None,
        "later_turn_per_stream_tok_s": round(later_per_stream_tps, 2) if later_per_stream_tps is not None else None,
        "later_p10_per_stream_tok_s": round(later_p10_per_stream_tps, 2) if later_p10_per_stream_tps is not None else None,
        "projected_later_turn_tok_s": round(projected_later_tps, 2) if projected_later_tps is not None else None,
        "estimated_later_turn_decode_tok_s": round(later_est, 2) if later_est is not None else None,
        "estimated_later_turn_mean_decoding": round(later_decoding, 2) if later_decoding is not None else None,
        "estimated_all_turn_decode_tok_s": round(all_est, 2) if all_est is not None else None,
        "estimated_all_turn_mean_decoding": round(all_decoding, 2) if all_decoding is not None else None,
        "turn0_ttft_med_ms": round(statistics.median([r["ttft_ms"] for r in turn0]), 1) if turn0 else 0.0,
        "later_ttft_med_ms": round(statistics.median([r["ttft_ms"] for r in later]), 1) if later else 0.0,
        "later_prompt_ms_med": round(statistics.median(later_prompt_ms), 1) if later_prompt_ms else 0.0,
        "later_fixed_overhead_med_ms": round(statistics.median(later_fixed_ms), 1) if later_fixed_ms else 0.0,
        "later_queue_ms_med": round(statistics.median(later_queue_ms), 1) if later_queue_ms else 0.0,
        "later_start_wait_ms_med": round(statistics.median(later_start_wait_ms), 1) if later_start_wait_ms else 0.0,
        "later_http_tok_ms_med": round(statistics.median(later_http_tok_ms), 1) if later_http_tok_ms else 0.0,
        "icl_p50_ms": round(pct(all_icls, 50), 2),
        "icl_p95_ms": round(pct(all_icls, 95), 2),
        "icl_p99_ms": round(pct(all_icls, 99), 2),
        "max_gap_p50_ms": round(pct(max_gaps, 50), 2) if max_gaps else 0.0,
        "max_gap_p95_ms": round(pct(max_gaps, 95), 2) if max_gaps else 0.0,
        "max_gap_p99_ms": round(pct(max_gaps, 99), 2) if max_gaps else 0.0,
        "max_gap_max_ms": round(max(max_gaps), 2) if max_gaps else 0.0,
        "valid_tool_calls": sum(r["valid_tools"] for r in ok_results),
        "invalid_tool_calls": sum(r["invalid_tools"] for r in results),
        "non_empty_turns": sum(1 for r in ok_results if r["non_empty"]),
        "estimated_last_wave_overlap_s": round(overlap_s, 2) if overlap_s is not None else None,
        "timing_note": TIMING_ESTIMATE_NOTE,
    }
    return summary, results


def estimated_decode(turns):
    """Estimate aggregate post-first decode tok/s and mean concurrency from reconstructed intervals.

    Intervals are reconstructed as [completion_anchor - server_predicted_ms, completion_anchor].
    Returns (None, None) when no turns completed or any completed turn lacks server decode timing.
    """
    completed = [r for r in turns if r.get("completed", True)]
    if not completed:
        return None, None
    if any(r.get("predicted_per_s") is None for r in completed):
        return None, None
    spans = []
    for r in completed:
        d_tok = max(0, r["predicted_n"] - 1)
        if d_tok == 0:
            continue
        d_start = r.get("decode_start")
        d_end = r.get("decode_end")
        if d_start is None or d_end is None or d_end <= d_start:
            return None, None
        spans.append((d_start, d_end, d_tok))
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
        return None, None
    return sum(n for _, _, n in spans) / union, area / union


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8103")
    ap.add_argument("--model", default="Inkling-2-Small-abliterated-e4853745-Q3_K_M-imatrix")
    ap.add_argument("--sessions-file", default=None)
    ap.add_argument("--workload", choices=sorted(WORKLOAD_PRESETS), default=None,
                    help="Named preset (e.g. warm23, c8-fixed); sets defaults for unset levels/turns/flags")
    ap.add_argument("--levels", default=None)
    ap.add_argument("--turns", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--max-chars", type=int, default=48000)
    ap.add_argument("--target-ctx-tokens", type=int, default=0,
                    help="Optional target context in tokens via deterministic shared code prefix (e.g. 65536, 131072, 245760)")
    ap.add_argument("--stagger", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--ignore-eos", action="store_true", default=None)
    ap.add_argument("--no-cache-prompt", action="store_true", default=None)
    ap.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=None,
                    help="Prime session KV prefixes outside the timed window before measuring (default on for warm23)")
    ap.add_argument("--run-id", default=None,
                    help="Optional run nonce for per-level prompt isolation (default: fresh random id per run)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    preset = WORKLOAD_PRESETS.get(args.workload, {})
    if args.levels is None:
        args.levels = preset.get("levels", "1,4,8,23")
    if args.turns is None:
        args.turns = preset.get("turns", 4)
    if args.max_tokens is None:
        args.max_tokens = preset.get("max_tokens", 256)
    if args.ignore_eos is None:
        args.ignore_eos = preset.get("ignore_eos", False)
    if args.no_cache_prompt is None:
        args.no_cache_prompt = not preset.get("cache_prompt", True)
    if args.warmup is None:
        args.warmup = preset.get("warmup", False)

    if args.sessions_file is None and args.workload is None and not os.environ.get("CC_SESSIONS_FILE"):
        default_file = Path(__file__).with_name("cc_real_sessions.jsonl")
        if not default_file.is_file():
            ap.error("provide --sessions-file or --workload")
    try:
        args.level_list = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    except ValueError:
        ap.error(f"invalid --levels value: {args.levels!r}")
    if (not args.level_list or min(args.level_list) < 1 or
            args.turns < 1 or args.max_tokens < 1 or args.max_chars < 1 or args.target_ctx_tokens < 0 or
            args.temperature < 0 or not 0.0 < args.top_p <= 1.0 or args.top_k < 0 or not 0.0 <= args.min_p <= 1.0):
        ap.error("invalid level, turn, context, or sampling parameter")
    return args


def resolve_sessions_path(args):
    if args.sessions_file:
        path = Path(args.sessions_file)
        if not path.is_file():
            raise SystemExit(f"--sessions-file does not exist: {path}")
        return path, "file"
    env_path = os.environ.get("CC_SESSIONS_FILE")
    if env_path:
        path = Path(env_path)
        if not path.is_file():
            raise SystemExit(f"CC_SESSIONS_FILE does not exist: {path}")
        return path, "file"
    sibling = Path(__file__).with_name("cc_real_sessions.jsonl")
    if sibling.is_file():
        return sibling, "file"
    return None, "synthetic"


def load_sessions(args, need):
    """Load only the sessions needed for max(levels), falling back to synthetic sessions for --workload."""
    effective_max_chars = max(args.max_chars, args.target_ctx_tokens * 3) if args.target_ctx_tokens > 0 else args.max_chars
    path, source = resolve_sessions_path(args)
    args.session_source = source
    args.resolved_sessions_file = str(path) if path is not None else None
    if path is None:
        if args.workload is not None:
            return build_synthetic_sessions(need, turns=args.turns)
        raise SystemExit("No sessions file found; pass --sessions-file or --workload")
    loaded = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            cuts, tools = extract_turn_cuts(row, max_turns=args.turns, max_chars=effective_max_chars)
            if len(cuts) >= args.turns:
                loaded.append({
                    "task_id": (row.get("metadata") or {}).get("task_id", f"sess-{idx}"),
                    "cuts": cuts,
                    "tools": tools,
                })
                if len(loaded) >= need:
                    break
    if len(loaded) < need:
        raise SystemExit(f"Need {need} sessions with >= {args.turns} turns, only found {len(loaded)}")
    return loaded


def apply_target_ctx_padding(sessions, target_ctx_tokens, max_sessions=None):
    """Apply one deterministic shared code prefix only to the selected sessions."""
    if target_ctx_tokens <= 0 or not sessions:
        return 0
    selected = sessions[:max_sessions] if max_sessions is not None else sessions
    if not selected:
        return 0
    base_estimates = [
        (len(json.dumps(s["cuts"][0])) + len(json.dumps(s["tools"]))) / 3.2
        for s in selected
    ]
    pad_tokens = max(0, target_ctx_tokens - int(statistics.median(base_estimates)))
    if pad_tokens <= 0:
        return 0
    shared_prefix = build_shared_code_prefix(pad_tokens)
    cache = {}
    for sess in selected:
        sess["cuts"] = pad_session_cuts(sess["cuts"], shared_prefix, cache=cache)
    return pad_tokens


def _tag_tools_for_level(tools, prefix):
    """Clone tools with prefix in the first tool's description (rendered before system by Inkling's template)."""
    if not tools or not isinstance(tools, list) or not isinstance(tools[0], dict):
        return tools
    copied = list(tools)
    first = dict(copied[0])
    if isinstance(first.get("function"), dict):
        fn = dict(first["function"])
        desc = fn.get("description") or ""
        fn["description"] = f"{prefix} {desc}".strip()
        first["function"] = fn
    else:
        desc = first.get("description") or ""
        first["description"] = f"{prefix} {desc}".strip()
    copied[0] = first
    return copied


def tag_sessions_for_level(sessions, level_tag):
    """Clone session cuts and tools with a shared per-level nonce prefix to prevent KV carryover."""
    if not level_tag:
        return sessions
    prefix = f"[bench {level_tag}]"
    cache = {}
    return [
        {
            **sess,
            "cuts": pad_session_cuts(sess["cuts"], prefix, cache=cache),
            "tools": _tag_tools_for_level(sess.get("tools"), prefix),
        }
        for sess in sessions
    ]


def main(argv=None):
    args = parse_args(argv)
    levels = args.level_list
    need = max(levels)
    run_id = getattr(args, "run_id", None) or uuid.uuid4().hex[:8]
    selected = load_sessions(args, need)
    session_source = getattr(args, "session_source", "file")
    sessions_file = getattr(args, "resolved_sessions_file", None)
    if session_source == "synthetic":
        print("WARNING: using synthetic sessions (no real sessions file provided)", flush=True)
    pad_tokens = apply_target_ctx_padding(selected, args.target_ctx_tokens, max_sessions=need)
    print(f"Loaded {len(selected)} sessions (source={session_source}, run_id={run_id}, tools={len(selected[0]['tools'])}, "
          f"workload={args.workload}, target_ctx_tokens={args.target_ctx_tokens}, pad_tokens={pad_tokens}); "
          f"running levels {levels}", flush=True)

    workload_effective = (
        f"{args.workload}:synthetic" if (args.workload and session_source == "synthetic") else args.workload
    )
    report = {
        "run_id": run_id,
        "workload": args.workload,
        "workload_effective": workload_effective,
        "warmup": args.warmup,
        "session_source": session_source,
        "sessions_file": sessions_file,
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
    for idx, lvl in enumerate(levels):
        level_tag = f"run={run_id} level={lvl} idx={idx}"
        level_sessions = tag_sessions_for_level(selected[:lvl], level_tag)
        print(f"=== Running concurrency={lvl}, turns={args.turns}, max_tokens={args.max_tokens}, warmup={args.warmup}, tag={level_tag} ===", flush=True)
        summ, rows = run_level(args.url, args.model, level_sessions, lvl, args.turns, args.max_tokens, args.stagger, args.seed,
                               temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
                               ignore_eos=args.ignore_eos, cache_prompt=not args.no_cache_prompt,
                               warmup=args.warmup, level_tag=level_tag)
        print(json.dumps(summ), flush=True)
        report["levels"].append({"summary": summ, "turns": [{k: v for k, v in r.items() if k != "inter_chunk_ms"} for r in rows]})

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {args.out}", flush=True)
    has_errors = any(
        entry["summary"]["error_turns"] > 0 or bool(entry["summary"].get("warmup_errors"))
        for entry in report["levels"]
    )
    return 1 if has_errors else 0


if __name__ == "__main__":
    raise SystemExit(
        "cc_turns_bench.py short 256-token CLI runs are retired; use scripts/inkling2/agentic_bench.py "
        "(--tiers 200k,240k, multi-turn 1k-4k tool outputs, 512-768 generated tokens)."
    )
