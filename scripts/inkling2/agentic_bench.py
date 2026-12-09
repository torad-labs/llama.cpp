#!/usr/bin/env python3
"""Real-world agentic coding benchmark against a running llama-server (Inkling 2).

Models Claude Code / Antigravity style coding sessions instead of short bursts: a rich coding system prompt, 25
developer tool schemas, a repository snapshot of 200k or 240k tokens by default, and follow-up turns that each inject 1,000 to
4,000 tokens of tool output (file slices, compiler errors, test failures, diffs, grep hits, build logs) and ask for
512 to 1,024 generated tokens.

  --mode fleet (default)  agents of mixed repository sizes arrive staggered, share repository prefixes in clusters,
                          think between turns and run together at each level (default c=1,8,23)
  --mode tier             every agent at one context tier (default 200k,240k) at each level

Reports JSON (--out) and a console summary per point: cold vs cached TTFT, prefill tok/s, active aggregate and
end-to-end decode tok/s, per-stream tok/s, SSE inter-chunk latency, KV cache hit %, DSpark acceptance (/metrics,
server started with --metrics), checkpoint creates/restores (/ledger, server started with GGML_LEDGER=1), errors,
and tool-call / code-block sanity.
"""
import argparse
import concurrent.futures
import http.client
import json
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid

from cc_turns_bench import (
    _check_accounting_fields,
    _parse_float_field,
    _parse_int_field,
    estimated_decode,
    extract_prompt_cache_counts,
    format_stream_error,
    pct,
    read_http_error_body,
    server_decode_rate,
    validate_tool_calls,
)
from long_ctx_bench import diff_spec_metrics, scrape_spec_metrics

DEFAULT_CHARS_PER_TOKEN = 2.45  # Inkling 2 tokenizer on Python source (long_ctx_bench calibration)
LEDGER_STAGES = ("stage.ckpt_create", "stage.ckpt_restore")
MODE_TIERS = {"fleet": "200k,240k", "tier": "200k,240k"}
MODE_CLUSTER = {"fleet": 3, "tier": 1}
MIN_REAL_TIER_TOKENS = 200 * 1024
MIN_REAL_MAX_TOKENS = 512
MIN_REAL_TURNS = 2

SYSTEM_PROMPT = """You are an autonomous software engineering agent working inside a developer's repository through tools.
You plan, read code, edit files, run builds and tests, and report results. You work until the task is done or you
are blocked on a decision only the developer can make.

# How you work
- Read before you write. Open the files you will change and the code that calls them, and understand the existing
  patterns, naming and error handling before you edit. Never guess an API: search for its definition.
- Prefer the smallest change that fully solves the problem at its cause. Do not add fallbacks, retries or flags to
  hide a failure you do not understand; find why it fails.
- Keep the code style of the file you are in: indentation, naming, comment density, import order.
- Never leave the build broken. After an edit, build the affected target and run the tests that cover it.
- When a test fails, read the failure output fully. Distinguish a real regression from a flaky or pre-existing
  failure, and say which one it is with the evidence.
- Do not delete or overwrite work you did not create. Before a destructive command (reset, checkout of a path,
  force push, rm -rf) ask the developer.
- Keep secrets out of logs, commits and replies. Never print tokens, keys or passwords you find in files.

# Tools
- Use read_file with offset and limit for large files instead of reading the whole file.
- Use grep and glob to find code. Use search_symbols and find_references for definitions and call sites.
- Use edit_file for exact replacements. The old_string must match the file exactly and be unique, or the edit fails.
- Use multi_edit for several edits to one file, apply_patch for edits that span files.
- Use run_tests with a filter to run the narrowest set of tests that proves the change, then the wider suite.
- Use run_command for anything else (scripts, package managers). Prefer non-interactive flags.
- Use git_status and git_diff to review your own changes before you report them.
- Use todo_write to plan multi-step work and keep the list current as you finish items.
- Use spawn_subagent only for independent research that would otherwise flood your context.
- Call several tools in one turn when they do not depend on each other.

# Editing rules
- Make every edit compile on its own. Update all call sites when you change a signature.
- Keep functions short and named for what they do. Remove code your change makes dead.
- Add a comment only where the code cannot say why. No comments that restate the code.
- Match the error handling of the module: return codes, exceptions or result types as the module already does.
- Tests: extend the existing test file for the module. Test behavior, not implementation details. One test per
  behavior, with a name that says what breaks if it fails.

# Builds and tests
- C++: configure once, then build only the targets you changed. Treat new warnings in touched files as errors.
- Python: run the module's tests with pytest -q and the type checker if the project uses one.
- TypeScript: run tsc --noEmit for the package and the package's test runner.
- Rust: cargo check first, then cargo test for the crate you changed.
- Long runs go in the background; wait for them to finish instead of polling.

# Reporting
- Lead with what changed and whether the build and tests pass. Quote the exact failing test names and errors.
- Give file paths with line numbers for every claim about the code.
- Say what you did not verify. Never claim a test passed that you did not run.
- Keep replies short. Use code blocks for code, commands and diffs.

# Git
- Commit only when asked. Stage files by name, never everything. Write commit messages that say what changed and
  why, with the measurement behind a performance change.
- Never rewrite published history. Never skip hooks.

# Environment
- The repository is checked out at the working directory. The shell is bash on Linux. Network access is limited to
  package registries. Tools return their output as text; large outputs are truncated at 30000 characters.
"""


def _fn(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_S = {"type": "string"}
_I = {"type": "integer"}
_B = {"type": "boolean"}
_PATHS = {"type": "array", "items": {"type": "string"}}

TOOLS = [
    _fn("read_file", "Read a file from the repository. Returns numbered lines.",
        {"path": _S, "offset": {**_I, "description": "First line, 1-based"}, "limit": {**_I, "description": "Lines to read"}},
        ["path"]),
    _fn("write_file", "Create or overwrite a file with the given content.", {"path": _S, "content": _S}, ["path", "content"]),
    _fn("edit_file", "Replace an exact, unique string in a file.",
        {"path": _S, "old_string": _S, "new_string": _S, "replace_all": _B}, ["path", "old_string", "new_string"]),
    _fn("multi_edit", "Apply several exact replacements to one file, in order.",
        {"path": _S, "edits": {"type": "array", "items": {"type": "object", "properties": {"old_string": _S, "new_string": _S},
                                                          "required": ["old_string", "new_string"]}}},
        ["path", "edits"]),
    _fn("apply_patch", "Apply a unified diff that may span several files.", {"patch": _S}, ["patch"]),
    _fn("list_dir", "List a directory.", {"path": _S, "depth": _I}, ["path"]),
    _fn("glob", "Find files by glob pattern.", {"pattern": _S, "path": _S}, ["pattern"]),
    _fn("grep", "Search file contents with a regular expression.",
        {"pattern": _S, "path": _S, "glob": _S, "case_insensitive": _B, "context": _I,
         "output_mode": {"type": "string", "enum": ["content", "files_with_matches", "count"]}},
        ["pattern"]),
    _fn("search_symbols", "Find symbol definitions by name.",
        {"query": _S, "kind": {"type": "string", "enum": ["function", "class", "variable", "type", "any"]}}, ["query"]),
    _fn("find_references", "Find call sites and uses of a symbol.", {"symbol": _S, "path": _S}, ["symbol"]),
    _fn("run_tests", "Run tests for a target, optionally filtered.",
        {"target": _S, "filter": _S, "timeout_s": _I}, ["target"]),
    _fn("run_command", "Run a shell command in the repository.",
        {"command": _S, "cwd": _S, "timeout_s": _I, "background": _B}, ["command"]),
    _fn("build", "Build a target.", {"target": _S, "config": {"type": "string", "enum": ["Debug", "Release", "RelWithDebInfo"]}},
        ["target"]),
    _fn("lint", "Run the linter on paths.", {"paths": _PATHS, "fix": _B}, ["paths"]),
    _fn("typecheck", "Run the type checker for a project.", {"project": _S}, []),
    _fn("format_code", "Format files with the project's formatter.", {"paths": _PATHS}, ["paths"]),
    _fn("git_status", "Show the working tree status.", {}, []),
    _fn("git_diff", "Show changes against a base.", {"base": _S, "paths": _PATHS, "staged": _B}, []),
    _fn("git_log", "Show recent commits.", {"max_count": _I, "path": _S}, []),
    _fn("git_show", "Show one commit or object.", {"ref": _S}, ["ref"]),
    _fn("git_commit", "Commit the named paths.", {"message": _S, "paths": _PATHS}, ["message", "paths"]),
    _fn("git_branch", "Create and switch to a branch.", {"name": _S, "base": _S}, ["name"]),
    _fn("todo_write", "Replace the task list.",
        {"todos": {"type": "array", "items": {"type": "object", "properties": {
            "content": _S,
            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
            "priority": {"type": "string", "enum": ["high", "medium", "low"]}},
            "required": ["content", "status"]}}},
        ["todos"]),
    _fn("web_fetch", "Fetch a URL and answer a question about it.", {"url": _S, "prompt": _S}, ["url", "prompt"]),
    _fn("spawn_subagent", "Run an independent research task in a fresh context.",
        {"description": _S, "prompt": _S, "subagent_type": {"type": "string", "enum": ["explore", "review", "general"]}},
        ["description", "prompt"]),
]

# the tool output each tool's result looks like; tools without an entry return a mix
TOOL_OUTPUT_KIND = {
    "read_file": "file_slice", "grep": "grep", "search_symbols": "grep", "find_references": "grep", "glob": "grep",
    "run_tests": "test_failure", "build": "compiler_errors", "typecheck": "compiler_errors", "lint": "compiler_errors",
    "git_diff": "diff", "git_show": "diff", "apply_patch": "diff", "run_command": "build_log",
}
OUTPUT_KINDS = ("file_slice", "compiler_errors", "test_failure", "diff", "grep", "build_log")

TASKS = [
    "The scheduler admits a partial batch and then stalls when a request is cancelled mid-prefill. Find the cause and fix it.",
    "Add a bounded LRU cache to the tokenizer front end and cover eviction with tests.",
    "The nightly build fails on the planner module after the last refactor. Make it build and keep the tests green.",
    "Profile shows the request router copying the whole header map per request. Remove the copy without changing behavior.",
    "Port the retry policy in the HTTP client from fixed delays to exponential backoff with jitter, with tests.",
    "A user reports that saving a session twice corrupts the index file. Reproduce it with a test and fix it.",
    "Split the 1,800-line storage module into reader and writer parts without changing its public interface.",
    "The metrics exporter double counts cancelled requests. Fix the accounting and add a regression test.",
]

_VERBS = ["load", "parse", "admit", "plan", "merge", "flush", "resolve", "encode", "decode", "score", "route", "evict",
          "commit", "verify", "split", "build", "rank", "fetch", "apply", "drain"]
_NOUNS = ["batch", "request", "segment", "token", "session", "index", "shard", "frame", "header", "record", "policy",
          "window", "budget", "chunk", "route", "plan", "cursor", "ledger", "snapshot", "queue"]
_ATTRS = ["weight", "size", "offset", "priority", "deadline", "count", "score", "epoch", "rank", "length"]
_MODULES = ["engine", "scheduler", "planner", "storage", "router", "tokenizer", "client", "metrics", "cache", "server"]
_EXTS = [".py", ".cpp", ".ts", ".py", ".cpp", ".rs"]


def parse_size(text):
    """'64k' -> 65536, '1500' -> 1500."""
    t = str(text).strip().lower()
    mult = 1
    if t.endswith("k"):
        mult, t = 1024, t[:-1]
    elif t.endswith("m"):
        mult, t = 1024 * 1024, t[:-1]
    value = int(float(t) * mult)
    if value <= 0:
        raise ValueError(f"size must be positive: {text!r}")
    return value


def parse_sizes(spec):
    return [parse_size(s) for s in str(spec).split(",") if s.strip()]


def parse_range(spec, name):
    parts = [p for p in str(spec).split(",") if p.strip()]
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2:
        raise ValueError(f"{name} must be MIN,MAX or one value: {spec!r}")
    lo, hi = (float(p) for p in parts)
    if lo < 0 or hi < lo:
        raise ValueError(f"{name} must satisfy 0 <= MIN <= MAX: {spec!r}")
    return lo, hi


def size_label(n):
    return f"{n // 1024}k" if n % 1024 == 0 else str(n)


def _ident(rng):
    return f"{rng.choice(_VERBS)}_{rng.choice(_NOUNS)}"


def _camel(name):
    head, *rest = name.split("_")
    return head + "".join(w.capitalize() for w in rest)


def _code_unit(rng, ext, tag):
    """One function in the file's language, about 10-16 lines."""
    name = _ident(rng)
    noun = rng.choice(_NOUNS)
    attr = rng.choice(_ATTRS)
    limit = rng.randint(2, 97)
    if ext == ".py":
        return (f"def {name}_{tag}(items, {noun}_limit={limit}, strict=False):\n"
                f"    \"\"\"{name.replace('_', ' ').capitalize()} for every {noun} under the limit.\"\"\"\n"
                f"    if not items:\n"
                f"        raise ValueError(\"{name} needs at least one {noun}\")\n"
                f"    kept, dropped = [], 0\n"
                f"    for idx, item in enumerate(items):\n"
                f"        if item.{attr} > {noun}_limit or (strict and idx % {limit} == 0):\n"
                f"            dropped += 1\n"
                f"            continue\n"
                f"        kept.append((idx, item.{attr}))\n"
                f"    return kept, dropped\n\n\n")
    if ext == ".cpp":
        fn = _camel(name)
        return (f"static int32_t {fn}_{tag}(const std::vector<{noun.capitalize()}> & items, int32_t limit) {{\n"
                f"    if (items.empty()) {{\n"
                f"        throw std::invalid_argument(\"{fn}: empty {noun} list\");\n"
                f"    }}\n"
                f"    int32_t kept = 0;\n"
                f"    for (size_t i = 0; i < items.size(); ++i) {{\n"
                f"        if (items[i].{attr} > limit || i % {limit} == 0) {{\n"
                f"            continue;\n"
                f"        }}\n"
                f"        kept += items[i].{attr};\n"
                f"    }}\n"
                f"    return kept;\n"
                f"}}\n\n")
    if ext == ".rs":
        return (f"pub fn {name}_{tag}(items: &[{noun.capitalize()}], limit: u32) -> Result<u32, Error> {{\n"
                f"    if items.is_empty() {{\n"
                f"        return Err(Error::Empty(\"{noun}\"));\n"
                f"    }}\n"
                f"    let mut kept = 0u32;\n"
                f"    for (i, item) in items.iter().enumerate() {{\n"
                f"        if item.{attr} > limit || i % {limit} == 0 {{\n"
                f"            continue;\n"
                f"        }}\n"
                f"        kept += item.{attr};\n"
                f"    }}\n"
                f"    Ok(kept)\n"
                f"}}\n\n")
    fn = _camel(name)
    return (f"export function {fn}{tag.capitalize()}(items: {noun.capitalize()}[], limit = {limit}): number {{\n"
            f"  if (items.length === 0) {{\n"
            f"    throw new Error(\"{fn}: empty {noun} list\");\n"
            f"  }}\n"
            f"  let kept = 0;\n"
            f"  items.forEach((item, i) => {{\n"
            f"    if (item.{attr} > limit || i % {limit} === 0) {{\n"
            f"      return;\n"
            f"    }}\n"
            f"    kept += item.{attr};\n"
            f"  }});\n"
            f"  return kept;\n"
            f"}}\n\n")


def _path(rng, ext):
    return f"src/{rng.choice(_MODULES)}/{rng.choice(_NOUNS)}_{rng.choice(_VERBS)}{ext}"


def make_source_file(rng, target_chars, ext=None):
    ext = ext or rng.choice(_EXTS)
    path = _path(rng, ext)
    parts, n = [], 0
    unit = 0
    while n < target_chars:
        u = _code_unit(rng, ext, f"u{unit}")
        parts.append(u)
        n += len(u)
        unit += 1
    return path, "".join(parts)


def make_repo(repo_id, approx_tokens, chars_per_token):
    """A deterministic repository snapshot of about approx_tokens tokens: the same id gives the same text."""
    rng = random.Random(f"repo:{repo_id}")
    target = int(approx_tokens * chars_per_token)
    head = f"<repository name=\"{repo_id}\">\n"
    parts, n = [head], len(head)
    while n < target:
        path, body = make_source_file(rng, min(rng.randint(2500, 9000), max(400, target - n)))
        chunk = f"=== {path} ===\n{body}"
        parts.append(chunk)
        n += len(chunk)
    parts.append("</repository>\n")
    return "".join(parts)


def _numbered(text, first=1):
    return "".join(f"{i:6d}\t{line}\n" for i, line in enumerate(text.splitlines(), first))


def _out_file_slice(rng, target):
    path, body = make_source_file(rng, target)
    first = rng.randint(1, 400)
    return f"{path} (lines {first}-{first + body.count(chr(10))})\n" + _numbered(body, first)


def _out_compiler_errors(rng, target):
    parts, n = [], 0
    while n < target:
        ext = rng.choice([".cpp", ".rs", ".ts"])
        path = _path(rng, ext)
        line, col = rng.randint(10, 2000), rng.randint(1, 60)
        fn, other = _camel(_ident(rng)), _camel(_ident(rng))
        noun = rng.choice(_NOUNS).capitalize()
        if ext == ".cpp":
            s = (f"{path}:{line}:{col}: error: no matching function for call to '{fn}(const {noun}&, int)'\n"
                 f" {line:5d} |     auto r = {fn}(item, budget);\n"
                 f"       |              ^~~~~~~~~~~~~~~~~~\n"
                 f"{path[:-4]}.h:{line // 3}:10: note: candidate: 'int32_t {fn}(const {noun}&, size_t, bool)'\n"
                 f"{path}:{line + 7}:5: warning: unused variable '{other}' [-Wunused-variable]\n")
        elif ext == ".rs":
            s = (f"error[E0308]: mismatched types\n"
                 f"  --> {path}:{line}:{col}\n"
                 f"   |\n"
                 f"{line:3d} |     let kept: u32 = {fn.lower()}(&items, limit)?;\n"
                 f"   |               ---   ^^^^^^^^^^^^^^^^^^^^^^^ expected `u32`, found `usize`\n"
                 f"   |               |\n"
                 f"   |               expected due to this\n\n")
        else:
            s = (f"{path}({line},{col}): error TS2345: Argument of type '{noun} | undefined' is not assignable to "
                 f"parameter of type '{noun}'.\n"
                 f"  Type 'undefined' is not assignable to type '{noun}'.\n")
        parts.append(s)
        n += len(s)
    parts.append(f"{rng.randint(3, 40)} errors generated.\nninja: build stopped: subcommand failed.\n")
    return "".join(parts)


def _out_test_failure(rng, target):
    parts, n = [], 0
    while n < target:
        test = f"test_{_ident(rng)}"
        attr = rng.choice(_ATTRS)
        a, b = rng.randint(0, 99), rng.randint(0, 99)
        path = f"tests/test_{rng.choice(_MODULES)}.py"
        s = (f"________________________________ {test} ________________________________\n\n"
             f"    def {test}():\n"
             f"        plan = build_plan(make_items({a}), limit={b})\n"
             f">       assert plan.{attr} == [{a}, {b}, {a + b}]\n"
             f"E       AssertionError: assert [{a}, {b}, {a + b + 1}] == [{a}, {b}, {a + b}]\n"
             f"E         At index 2 diff: {a + b + 1} != {a + b}\n"
             f"E         Full diff:\n"
             f"E         - [{a}, {b}, {a + b}]\n"
             f"E         + [{a}, {b}, {a + b + 1}]\n\n"
             f"{path}:{rng.randint(20, 900)}: AssertionError\n")
        parts.append(s)
        n += len(s)
    parts.append(f"=========== {rng.randint(1, 9)} failed, {rng.randint(100, 900)} passed in {rng.uniform(3, 90):.2f}s ===========\n")
    return "".join(parts)


def _out_diff(rng, target):
    parts, n = [], 0
    while n < target:
        ext = rng.choice(_EXTS)
        path = _path(rng, ext)
        _, old = make_source_file(rng, 500, ext)
        _, new = make_source_file(rng, 500, ext)
        line = rng.randint(1, 1500)
        old_lines, new_lines = old.splitlines(), new.splitlines()
        s = (f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
             f"@@ -{line},{len(old_lines)} +{line},{len(new_lines)} @@\n"
             + "".join(f"-{x}\n" for x in old_lines) + "".join(f"+{x}\n" for x in new_lines))
        parts.append(s)
        n += len(s)
    return "".join(parts)


def _out_grep(rng, target):
    parts, n = [], 0
    sym = _ident(rng)
    while n < target:
        path = _path(rng, rng.choice(_EXTS))
        s = f"{path}:{rng.randint(1, 3000)}:    result = {sym}(items, limit={rng.randint(1, 64)})  # {rng.choice(_NOUNS)}\n"
        parts.append(s)
        n += len(s)
    return "".join(parts)


def _out_build_log(rng, target):
    parts, n = [], 0
    total = rng.randint(400, 2400)
    step = 1
    while n < target:
        path = _path(rng, ".cpp")
        if rng.random() < 0.15:
            s = (f"{path}:{rng.randint(1, 900)}:{rng.randint(1, 40)}: warning: comparison of integers of different "
                 f"signs: 'int' and 'size_t' [-Wsign-compare]\n")
        else:
            s = f"[{step}/{total}] Building CXX object {path.replace('src/', 'build/obj/')}.o\n"
            step += 1
        parts.append(s)
        n += len(s)
    return "".join(parts)


_OUTPUTS = {
    "file_slice": _out_file_slice, "compiler_errors": _out_compiler_errors, "test_failure": _out_test_failure,
    "diff": _out_diff, "grep": _out_grep, "build_log": _out_build_log,
}


def make_tool_output(kind, seed, approx_tokens, chars_per_token):
    """Deterministic tool output of about approx_tokens tokens."""
    rng = random.Random(f"out:{kind}:{seed}")
    return _OUTPUTS[kind](rng, int(approx_tokens * chars_per_token))


def count_code_blocks(text):
    """(complete fenced code blocks, unbalanced fence) of a reply."""
    fences = sum(1 for line in (text or "").splitlines() if line.lstrip().startswith("```"))
    return fences // 2, fences % 2 == 1


def plan_level(concurrency, tiers, cluster_size, stagger_s, seed, label, run_id):
    """Agents of one point: their repository, its size, their task and their arrival time.

    Agent i gets tier i % len(tiers) (tier mode passes one size); agents of one tier share a repository snapshot in
    clusters of cluster_size. Arrivals are spaced by stagger_s on average, each gap jittered by +-50%. run_id makes the
    repositories new to a server that served an earlier run, so turn 0 stays cold; the arrivals do not depend on it.
    """
    rng = random.Random(f"plan:{label}:{seed}")
    agents = []
    per_tier = {}
    delay = 0.0
    for i in range(concurrency):
        ctx = tiers[i % len(tiers)]
        k = per_tier.get(ctx, 0)
        per_tier[ctx] = k + 1
        repo_id = f"{run_id}-{label}-{size_label(ctx)}-r{k // max(1, cluster_size)}"
        if i > 0:
            delay += stagger_s * rng.uniform(0.5, 1.5)
        agents.append({
            "agent": i,
            "repo_id": repo_id,
            "ctx_tokens": ctx,
            "task": TASKS[(i + seed) % len(TASKS)],
            "start_delay_s": round(delay, 3),
        })
    return agents


def first_user_message(agent, chars_per_token):
    repo = make_repo(agent["repo_id"], agent["ctx_tokens"], chars_per_token)
    return {"role": "user", "content": repo + f"\nYou are agent {agent['agent']}. Task: {agent['task']}\n"}


def build_payload(model, messages, max_tokens, seed, sampling, ignore_eos):
    return {
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "max_tokens": max_tokens,
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
        "top_k": sampling["top_k"],
        "min_p": sampling["min_p"],
        # a tool-call grammar and ignore_eos cannot go together: a forced-length turn keeps the tools declared, so the
        # prompt is the same, and writes its answer in text
        "tool_choice": "none" if ignore_eos else "auto",
        "ignore_eos": ignore_eos,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": True,
        "seed": seed,
    }


def _bad(what, value):
    return f"malformed SSE payload: {what} of type {type(value).__name__}"


def stream_turn(url, model, messages, max_tokens, seed, sampling, ignore_eos=False, timeout=3600):
    """One streamed /v1/chat/completions turn: timings, cache counts, the reply and its tool calls."""
    data = json.dumps(build_payload(model, messages, max_tokens, seed, sampling, ignore_eos)).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    chunk_ts, text, reasoning = [], [], []
    tool_calls = {}
    timings, usage = {}, {}
    finish_reason, saw_done, error = None, False, None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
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
                    error = f"malformed SSE JSON: {exc}"
                    break
                if not isinstance(ev, dict):
                    error = _bad("event", ev)
                    break
                if ev.get("error") is not None:
                    error = format_stream_error(ev["error"])
                    break
                now = time.monotonic()
                if isinstance(ev.get("timings"), dict) and ev["timings"]:
                    timings = ev["timings"]
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if not isinstance(choices, list) or (choices and not isinstance(choices[0], dict)):
                    error = _bad("choices", choices)
                    break
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                if not isinstance(delta, dict):
                    error = _bad("delta", delta)
                    break
                got = False
                for key, sink in (("content", text), ("reasoning_content", reasoning)):
                    piece = delta.get(key)
                    if piece is None:
                        continue
                    if not isinstance(piece, str):
                        error = _bad(f"delta.{key}", piece)
                        break
                    if piece:
                        sink.append(piece)
                        got = True
                if error:
                    break
                raw_calls = delta.get("tool_calls") or []
                if not isinstance(raw_calls, list):
                    error = _bad("delta.tool_calls", raw_calls)
                    break
                for tc in raw_calls:
                    if not isinstance(tc, dict):
                        error = _bad("tool_call", tc)
                        break
                    idx = tc.get("index", 0)
                    idx = idx if isinstance(idx, int) and not isinstance(idx, bool) else 0
                    entry = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if isinstance(tc.get("id"), str) and tc["id"]:
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if not isinstance(fn, dict):
                        error = _bad("tool_call.function", fn)
                        break
                    if isinstance(fn.get("name"), str):
                        entry["name"] += fn["name"]
                    if isinstance(fn.get("arguments"), str):
                        entry["arguments"] += fn["arguments"]
                    got = True
                if error:
                    break
                if got:
                    chunk_ts.append(now)
    except urllib.error.HTTPError as exc:
        error = f"HTTP {exc.code} on /v1/chat/completions: {read_http_error_body(exc)}"
    except (http.client.HTTPException, urllib.error.URLError, OSError, TimeoutError) as exc:
        error = f"transport error: {type(exc).__name__}: {exc}"
    t1 = time.monotonic()

    raw_pred = timings.get("predicted_n")
    if raw_pred is None:
        raw_pred = usage.get("completion_tokens")
    pred_n = _parse_int_field(raw_pred)
    if error is None and not (saw_done or finish_reason is not None):
        error = "truncated stream: EOF before terminal completion"
    if error is None and pred_n is None:
        error = f"missing or malformed completion token count: {raw_pred!r}"
    if error is None:
        error = _check_accounting_fields(timings, usage)
    completed = error is None
    pred_n = pred_n or 0

    prompt_n, cache_n, prompt_total = extract_prompt_cache_counts(timings, usage)
    prompt_ms = _parse_float_field(timings.get("prompt_ms")) or 0.0
    stream_tok_s, decode_s = server_decode_rate(timings, pred_n) if completed else (None, 0.0)
    anchor = chunk_ts[-1] if chunk_ts else t1
    # the prompt is read just before the first token: an empty reply has none, so its decode time is taken off the end
    prefill_end = chunk_ts[0] if chunk_ts else t1 - (_parse_float_field(timings.get("predicted_ms")) or 0.0) / 1000.0
    has_prefill = completed and bool(prompt_n) and prompt_ms > 0
    icl = [(chunk_ts[i] - chunk_ts[i - 1]) * 1000.0 for i in range(1, len(chunk_ts))]
    content = "".join(text)
    blocks, unbalanced = count_code_blocks(content)
    calls = [tool_calls[k] for k in sorted(tool_calls)]
    valid, invalid = validate_tool_calls(tool_calls, TOOLS) if completed else (0, len(calls))
    return {
        "completed": completed,
        "error": error,
        "ttft_ms": ((chunk_ts[0] if chunk_ts else t1) - t0) * 1000.0,
        "wall_s": t1 - t0,
        "t_end": t1,
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "prompt_tokens_total": prompt_total,
        "prompt_ms": prompt_ms,
        "prefill_tok_s": (prompt_n / prompt_ms * 1000.0) if has_prefill else None,
        "prefill_start": (prefill_end - prompt_ms / 1000.0) if has_prefill else None,
        "prefill_end": prefill_end if has_prefill else None,
        "predicted_n": pred_n,
        "predicted_per_s": stream_tok_s,
        "decode_start": (anchor - decode_s) if (completed and decode_s > 0 and pred_n > 1) else None,
        "decode_end": anchor if (completed and decode_s > 0 and pred_n > 1) else None,
        "inter_chunk_ms": icl,
        "finish_reason": finish_reason,
        "content": content,
        "reasoning": "".join(reasoning),
        "tool_calls": calls,
        "valid_tools": valid,
        "invalid_tools": invalid,
        "code_blocks": blocks,
        "unbalanced_fence": unbalanced,
        "empty_reply": completed and not (text or reasoning or tool_calls),
    }


def assistant_message(reply):
    """The reply as the client sends it back, so the next prompt extends the cached one."""
    msg = {"role": "assistant", "content": reply["content"]}
    if reply["reasoning"]:
        msg["reasoning_content"] = reply["reasoning"]
    calls = []
    for i, tc in enumerate(reply["tool_calls"]):
        try:
            ok = bool(tc["name"]) and isinstance(json.loads(tc["arguments"] or "{}"), dict)
        except json.JSONDecodeError:
            ok = False
        if not ok:
            # a client rejects a call it cannot parse: the reply goes back as text, the output as a user message
            return msg, []
        calls.append({"id": tc["id"] or f"call_{i}", "type": "function",
                      "function": {"name": tc["name"], "arguments": tc["arguments"] or "{}"}})
    if calls:
        msg["tool_calls"] = calls
    return msg, calls


def tool_results(calls, turn_seed, out_tokens, chars_per_token, turn):
    """The messages a client appends after a reply: one tool result per call, or a user message with the output."""
    if calls:
        share = max(1, out_tokens // len(calls))
        return [{"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"],
                 "content": make_tool_output(TOOL_OUTPUT_KIND.get(c["function"]["name"], OUTPUT_KINDS[(turn + i) % len(OUTPUT_KINDS)]),
                                             f"{turn_seed}:{i}", share, chars_per_token)}
                for i, c in enumerate(calls)]
    kind = OUTPUT_KINDS[turn % len(OUTPUT_KINDS)]
    out = make_tool_output(kind, turn_seed, out_tokens, chars_per_token)
    return [{"role": "user", "content": f"Output of the last step ({kind}):\n{out}\nContinue with the task."}]


def run_agent(args, agent, sampling, chars_per_token, t_level, gen_rng_seed):
    """One agent's coding session: turn 0 reads the repository, every later turn answers its tool output."""
    rng = random.Random(f"agent:{gen_rng_seed}:{agent['agent']}")
    time.sleep(agent["start_delay_s"])
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, first_user_message(agent, chars_per_token)]
    rows = []
    tool_lo, tool_hi = args.tool_tokens
    think_lo, think_hi = args.think_s
    for turn in range(args.turns):
        if args.min_gen_tokens > 0:
            max_tokens, ignore_eos = rng.randint(min(args.min_gen_tokens, args.max_tokens), args.max_tokens), True
        else:
            max_tokens, ignore_eos = args.max_tokens, False
        r = stream_turn(args.url, args.model, messages, max_tokens, args.seed + agent["agent"] * 1000 + turn,
                        sampling, ignore_eos=ignore_eos, timeout=args.timeout)
        r.update({"agent": agent["agent"], "turn": turn, "repo_id": agent["repo_id"], "ctx_tokens": agent["ctx_tokens"],
                  "requested_tokens": max_tokens, "t_start": r["t_end"] - r["wall_s"] - t_level})
        rows.append(r)
        if not r["completed"] or turn + 1 == args.turns:
            break
        msg, calls = assistant_message(r)
        out_tokens = rng.randint(int(tool_lo), int(tool_hi))
        r["tool_output_tokens"] = out_tokens
        messages = messages + [msg] + tool_results(calls, f"{agent['repo_id']}:{agent['agent']}:{turn}", out_tokens,
                                                   chars_per_token, turn)
        if think_hi > 0:
            time.sleep(rng.uniform(think_lo, think_hi))
    return rows


def http_json(url, path, timeout=30, data=None):
    req = urllib.request.Request(url.rstrip("/") + path, data=None if data is None else json.dumps(data).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except (http.client.HTTPException, urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError):
        return None


def calibrate_chars_per_token(url, timeout=60):
    """Characters per token of the bench's own text on the server's tokenizer, or None."""
    sample = make_repo("calibration", 4000, DEFAULT_CHARS_PER_TOKEN) + "".join(
        make_tool_output(k, "calibration", 500, DEFAULT_CHARS_PER_TOKEN) for k in OUTPUT_KINDS)
    res = http_json(url, "/tokenize", timeout=timeout, data={"content": sample})
    tokens = res.get("tokens") if isinstance(res, dict) else None
    if not tokens:
        return None
    return len(sample) / len(tokens)


def scrape_ledger(url):
    """The server's ledger slots, or None when GGML_LEDGER is off or the endpoint is missing."""
    res = http_json(url, "/ledger")
    if not isinstance(res, dict) or not res.get("on") or not isinstance(res.get("slots"), dict):
        return None
    return res["slots"]


def diff_ledger(before, after, completed_turns):
    if before is None or after is None:
        return None
    out = {}
    for name in LEDGER_STAGES:
        a, b = after.get(name) or {}, before.get(name) or {}
        n = int(a.get("n", 0)) - int(b.get("n", 0))
        us = int(a.get("sum", 0)) - int(b.get("sum", 0))
        key = name.split(".", 1)[1]
        out[key] = {
            "n": n,
            "sum_ms": round(us / 1000.0, 2),
            "mean_ms": round(us / n / 1000.0, 2) if n > 0 else None,
            "max_ms_since_start": round(int(a.get("max", 0)) / 1000.0, 2),
            "per_turn": round(n / completed_turns, 3) if completed_turns else None,
        }
    return out


def _p(vals, q):
    return round(pct(vals, q), 1) if vals else None


def _med(vals, nd=2):
    return round(statistics.median(vals), nd) if vals else None


def aggregate_prefill(turns):
    """Prompt tokens read per second while any turn read its prompt: the union of [first token - prompt_ms, first token]."""
    spans = [(r["prefill_start"], r["prefill_end"], r["prompt_n"]) for r in turns if r.get("prefill_start") is not None]
    if not spans:
        return None
    union = 0.0
    end = None
    for a, b, _ in sorted(spans):
        if end is None or a > end:
            union += b - a
            end = b
        elif b > end:
            union += b - end
            end = b
    return round(sum(n for _, _, n in spans) / union, 1) if union > 0 else None


def summarize(rows, wall_s, spec=None, ledger=None):
    ok = [r for r in rows if r["completed"]]
    cold = [r for r in ok if r["turn"] == 0]
    cached = [r for r in ok if r["turn"] > 0]
    icl = [x for r in ok for x in r["inter_chunk_ms"]]
    stream = [r["predicted_per_s"] for r in ok if r["predicted_per_s"] is not None]
    total_pred = sum(r["predicted_n"] for r in ok)
    active_tok_s, mean_decoding = estimated_decode(ok) if ok else (None, None)

    def hit(rs):
        rs = [r for r in rs if r["cache_n"] is not None and r["prompt_n"] is not None]
        tot = sum(r["cache_n"] + r["prompt_n"] for r in rs)
        return round(100.0 * sum(r["cache_n"] for r in rs) / tot, 2) if tot else None

    def prefill(rs):
        return _med([r["prefill_tok_s"] for r in rs if r["prefill_tok_s"] is not None], 1)

    calls = sum(len(r["tool_calls"]) for r in ok)
    return {
        "turns": len(rows),
        "completed_turns": len(ok),
        "error_turns": len(rows) - len(ok),
        "errors": [{"agent": r["agent"], "turn": r["turn"], "error": r["error"]} for r in rows if not r["completed"]][:20],
        "wall_s": round(wall_s, 2),
        "prompt_tokens": sum(r["prompt_n"] or 0 for r in ok),
        "cached_tokens": sum(r["cache_n"] or 0 for r in ok),
        "max_ctx_tokens": max((r["prompt_tokens_total"] or 0) + r["predicted_n"] for r in ok) if ok else 0,
        "ttft_cold_p50_ms": _p([r["ttft_ms"] for r in cold], 50),
        "ttft_cold_p95_ms": _p([r["ttft_ms"] for r in cold], 95),
        "ttft_cached_p50_ms": _p([r["ttft_ms"] for r in cached], 50),
        "ttft_cached_p95_ms": _p([r["ttft_ms"] for r in cached], 95),
        "prefill_cold_tok_s_p50": prefill(cold),
        "prefill_cached_tok_s_p50": prefill(cached),
        "prefill_agg_tok_s": aggregate_prefill(ok),
        "cache_hit_pct_turn0": hit(cold),
        "cache_hit_pct_cached_turns": hit(cached),
        "cache_hit_pct_all": hit(ok),
        "predicted_tokens": total_pred,
        "e2e_decode_tok_s": round(total_pred / wall_s, 2) if wall_s > 0 else None,
        "active_agg_decode_tok_s": round(active_tok_s, 2) if active_tok_s is not None else None,
        "mean_concurrent_decoding": round(mean_decoding, 2) if mean_decoding is not None else None,
        "per_stream_tok_s_p50": _med(stream),
        "per_stream_tok_s_p10": round(pct(stream, 10), 2) if stream else None,
        "icl_p50_ms": _p(icl, 50),
        "icl_p95_ms": _p(icl, 95),
        "icl_p99_ms": _p(icl, 99),
        "spec_accept_rate": spec.get("accept_rate") if spec else None,
        "spec_mean_len": spec.get("accept_len") if spec else None,
        "spec": spec,
        "checkpoints": ledger,
        "tool_calls": calls,
        "tool_calls_valid": sum(r["valid_tools"] for r in ok),
        "tool_calls_invalid": sum(r["invalid_tools"] for r in ok),
        "turns_with_tool_calls": sum(1 for r in ok if r["tool_calls"]),
        "code_blocks": sum(r["code_blocks"] for r in ok),
        "unbalanced_fences": sum(1 for r in ok if r["unbalanced_fence"]),
        "empty_replies": sum(1 for r in ok if r["empty_reply"]),
        "finish_reasons": {k: sum(1 for r in ok if r["finish_reason"] == k) for k in sorted({str(r["finish_reason"]) for r in ok})},
    }


def run_point(args, label, agents, sampling, chars_per_token):
    spec0, ledger0 = scrape_spec_metrics(args.url), scrape_ledger(args.url)
    t0 = time.monotonic()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(agents)) as pool:
        futs = [pool.submit(run_agent, args, a, sampling, chars_per_token, t0, f"{label}:{args.seed}") for a in agents]
        for f in futs:
            rows.extend(f.result())
    wall_s = time.monotonic() - t0
    spec = diff_spec_metrics(spec0, scrape_spec_metrics(args.url))
    ok_turns = sum(1 for r in rows if r["completed"])
    ledger = diff_ledger(ledger0, scrape_ledger(args.url), ok_turns)
    summary = summarize(rows, wall_s, spec, ledger)
    keep = ("agent", "turn", "repo_id", "ctx_tokens", "completed", "error", "ttft_ms", "prompt_n", "cache_n",
            "prompt_ms", "prefill_tok_s", "predicted_n", "requested_tokens", "predicted_per_s", "finish_reason",
            "valid_tools", "invalid_tools", "code_blocks", "unbalanced_fence", "empty_reply", "tool_output_tokens", "t_start", "wall_s")
    turns = []
    for r in sorted(rows, key=lambda r: (r["agent"], r["turn"])):
        t = {k: (round(r[k], 2) if isinstance(r.get(k), float) else r.get(k)) for k in keep}
        t["tool_calls"] = [c["name"] for c in r["tool_calls"]]
        t["icl_p50_ms"], t["icl_p99_ms"] = _p(r["inter_chunk_ms"], 50), _p(r["inter_chunk_ms"], 99)
        turns.append(t)
    return {"label": label, "concurrency": len(agents), "agents": agents, "summary": summary, "turns": turns}


def points(args):
    """(label, agents) of every point the run measures."""
    tiers = parse_sizes(args.tiers)
    out = []
    if args.mode == "fleet":
        for c in args.levels:
            label = f"fleet-c{c}"
            out.append((label, plan_level(c, tiers, args.cluster_size, args.stagger_s, args.seed, label, args.run_id)))
    else:
        for t in tiers:
            for c in args.levels:
                label = f"tier{size_label(t)}-c{c}"
                out.append((label, plan_level(c, [t], args.cluster_size, args.stagger_s, args.seed, label, args.run_id)))
    return out


def fmt(v, nd=1):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def print_summary(point, file=sys.stdout):
    s = point["summary"]
    ck = s["checkpoints"] or {}
    cc, cr = ck.get("ckpt_create") or {}, ck.get("ckpt_restore") or {}
    sizes = sorted({a["ctx_tokens"] for a in point["agents"]})
    print(f"\n== {point['label']}: {point['concurrency']} agents, repos {','.join(size_label(x) for x in sizes)} | "
          f"turns {s['completed_turns']}/{s['turns']} ok, {s['error_turns']} errors | wall {fmt(s['wall_s'])} s", file=file)
    print(f"  TTFT ms    cold p50 {fmt(s['ttft_cold_p50_ms'])} p95 {fmt(s['ttft_cold_p95_ms'])} | "
          f"cached p50 {fmt(s['ttft_cached_p50_ms'])} p95 {fmt(s['ttft_cached_p95_ms'])}", file=file)
    print(f"  prefill    cold p50 {fmt(s['prefill_cold_tok_s_p50'])} | cached p50 {fmt(s['prefill_cached_tok_s_p50'])} | "
          f"agg {fmt(s['prefill_agg_tok_s'])} tok/s | KV hit cached {fmt(s['cache_hit_pct_cached_turns'])}% "
          f"all {fmt(s['cache_hit_pct_all'])}%", file=file)
    print(f"  decode     active agg {fmt(s['active_agg_decode_tok_s'])} | e2e {fmt(s['e2e_decode_tok_s'])} tok/s | "
          f"per-stream p50 {fmt(s['per_stream_tok_s_p50'])} p10 {fmt(s['per_stream_tok_s_p10'])}", file=file)
    print(f"  SSE ICL ms p50 {fmt(s['icl_p50_ms'])} p95 {fmt(s['icl_p95_ms'])} p99 {fmt(s['icl_p99_ms'])} | "
          f"DSpark accept {fmt(s['spec_accept_rate'], 3)} mean len {fmt(s['spec_mean_len'], 2)}", file=file)
    print(f"  ckpt       create {fmt(cc.get('n'))} ({fmt(cc.get('per_turn'), 2)}/turn, mean {fmt(cc.get('mean_ms'))} ms, "
          f"sum {fmt(cc.get('sum_ms'))} ms) restore {fmt(cr.get('n'))} (sum {fmt(cr.get('sum_ms'))} ms)", file=file)
    print(f"  sanity     tool calls {s['tool_calls']} valid {s['tool_calls_valid']} invalid {s['tool_calls_invalid']} "
          f"({s['turns_with_tool_calls']} turns) | code blocks {s['code_blocks']} unbalanced {s['unbalanced_fences']} | "
          f"empty replies {s['empty_replies']} | "
          f"max ctx {s['max_ctx_tokens']}", file=file)
    for e in s["errors"][:3]:
        print(f"  error      agent {e['agent']} turn {e['turn']}: {e['error'][:200]}", file=file)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8103")
    ap.add_argument("--model", default="Inkling-2-Small-abliterated-e4853745-Q3_K_M-imatrix")
    ap.add_argument("--mode", choices=["fleet", "tier"], default="fleet")
    ap.add_argument("--levels", default="1,8,23", help="Concurrent agents per point (default: 1,8,23)")
    ap.add_argument("--tiers", help="Repository sizes in tokens: fleet mixes them, tier runs each (default: fleet "
                    f"{MODE_TIERS['fleet']}, tier {MODE_TIERS['tier']})")
    ap.add_argument("--turns", type=int, default=6, help="Turns per session (default: 6)")
    ap.add_argument("--tool-tokens", default="1000,4000", help="Tool output tokens injected per follow-up, MIN,MAX")
    ap.add_argument("--max-tokens", type=int, default=768, help="Generated tokens per turn, at most (default: 768)")
    ap.add_argument("--min-gen-tokens", type=int, default=512,
                    help="Each turn writes a length drawn from MIN..--max-tokens past EOS (ignore_eos, tool_choice none: "
                         "a long coding answer); 0 stops at the model's own EOS with tool calls allowed (default: 512)")
    ap.add_argument("--cluster-size", type=int, help="Agents sharing one repository snapshot (default: fleet 3, tier 1)")
    ap.add_argument("--stagger-s", type=float, default=1.0, help="Mean gap between agent arrivals (default: 1.0)")
    ap.add_argument("--think-s", default="0.5,3.0", help="Client think time between turns, MIN,MAX seconds")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-id", help="Tag of this run's repositories: a repeat run with the same id meets a warm cache "
                    "(default: a new random id)")
    ap.add_argument("--timeout", type=float, default=3600.0, help="Seconds per request")
    ap.add_argument("--chars-per-token", type=float, help="Skip calibration on /tokenize and use this ratio")
    ap.add_argument("--out", help="Write the JSON report here")
    ap.add_argument("--dry-run", action="store_true", help="Print the plan and exit without contacting the server")
    ap.add_argument("--allow-short-for-unit-test", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    args.levels = [int(x) for x in args.levels.split(",") if x.strip()]
    if not args.levels or min(args.levels) < 1:
        ap.error("--levels must list positive integers")
    args.tiers = args.tiers or MODE_TIERS[args.mode]
    try:
        tier_sizes = parse_sizes(args.tiers)
        args.tool_tokens = parse_range(args.tool_tokens, "--tool-tokens")
        args.think_s = parse_range(args.think_s, "--think-s")
    except ValueError as exc:
        ap.error(str(exc))
    if args.turns < 1 or args.max_tokens < 1 or args.min_gen_tokens < 0:
        ap.error("--turns and --max-tokens must be positive, --min-gen-tokens nonnegative")
    if not args.allow_short_for_unit_test:
        if min(tier_sizes) < MIN_REAL_TIER_TOKENS:
            ap.error(f"short-context benchmarks are disallowed: every --tiers value must be >= {MIN_REAL_TIER_TOKENS} (200k)")
        if args.max_tokens < MIN_REAL_MAX_TOKENS:
            ap.error(f"short decode benchmarks are disallowed: --max-tokens must be >= {MIN_REAL_MAX_TOKENS}")
        if args.turns < MIN_REAL_TURNS:
            ap.error(f"single-turn benchmarks are disallowed: --turns must be >= {MIN_REAL_TURNS}")
    if args.cluster_size is None:
        args.cluster_size = MODE_CLUSTER[args.mode]
    args.run_id = args.run_id or uuid.uuid4().hex[:8]
    if args.cluster_size < 1:
        ap.error("--cluster-size must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "min_p": args.min_p}
    plan = points(args)
    config = {k: v for k, v in vars(args).items() if k not in ("out",)}
    if args.dry_run:
        print(json.dumps({"config": config, "points": [{"label": l, "agents": a} for l, a in plan]}, indent=1))
        return 0
    cpt = args.chars_per_token or calibrate_chars_per_token(args.url) or DEFAULT_CHARS_PER_TOKEN
    props = http_json(args.url, "/props") or {}
    n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
    need = max(a["ctx_tokens"] for _, agents in plan for a in agents) + \
        (args.turns - 1) * int(args.tool_tokens[1]) + args.turns * args.max_tokens + 4096
    if isinstance(n_ctx, int) and need > n_ctx:
        print(f"warning: sessions may reach {need} tokens, over the slot context {n_ctx}", file=sys.stderr)
    print(f"agentic bench: mode {args.mode}, {len(plan)} points, chars/token {cpt:.3f}, slot context {n_ctx}", file=sys.stderr)
    report = {"bench": "agentic", "mode": args.mode, "run_id": args.run_id, "config": config, "chars_per_token": round(cpt, 4),
              "server": {"n_ctx_slot": n_ctx, "model": props.get("model_alias") or props.get("model_path")},
              "points": []}
    rc = 0
    for label, agents in plan:
        point = run_point(args, label, agents, sampling, cpt)
        report["points"].append(point)
        print_summary(point)
        if point["summary"]["error_turns"]:
            rc = 1
        if args.out:
            with open(args.out, "w") as f:
                json.dump(report, f, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
