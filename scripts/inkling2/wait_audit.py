#!/usr/bin/env python3
"""Static CPU/GPU boundary auditor for sync waits, hot CUDA alloc/graph ops, and FSM includes.

Enforces three static contracts without requiring a GPU:
  1. Host-blocking sync waits in hot engine files match reports/inkling2-wait-audit.json
     (dispositions: counter, kept-host-data, out-of-path; barrier=0).
  2. Hot-path CUDA alloc/free/VMM/graph-instantiate/exec-destroy sites in hot CUDA files
     match explicit 1-to-1 cold-path entries in alloc_graph_sites.
  3. Pure-CPU orchestration FSM files (server-orchestration-fsm.*, server-fsm-contract.*,
     src/orch-fsm/**) never include ggml*.h, llama*.h, cuda*.h, or reference GPU/engine APIs.

Usage:
  wait_audit.py --check --evidence reports/inkling2-wait-audit.json
  wait_audit.py --contracts --evidence reports/inkling2-wait-audit.json
  wait_audit.py --scan [--root .]
  wait_audit.py --scan-alloc [--root .]
  wait_audit.py --fsm-includes [--fsm-files ...] [--root .]
"""
import argparse
import json
import pathlib
import re
import sys

VALID_DISPOSITIONS = {"counter", "kept-host-data", "out-of-path"}
VALID_ALLOC_GRAPH_OPS = {
    "pin_alloc",
    "pin_free",
    "dev_alloc",
    "dev_free",
    "vmm",
    "graph_instantiate",
    "graph_exec_destroy",
}
VALID_COLD_PHASES = {
    "setup",
    "cold_growth",
    "cold_capture",
    "teardown",
    "fallback",
    "diag",
}

SYNC_CALL_RE = re.compile(
    r"\b(cudaStreamSynchronize|cudaEventSynchronize|cudaDeviceSynchronize|"
    r"ggml_backend_synchronize|ggml_backend_event_synchronize|ggml_backend_sched_synchronize)\s*\("
)
ALLOC_GRAPH_CALL_RE = re.compile(
    r"\b("
    r"cudaHostAlloc|cudaMallocHost|cudaFreeHost|"
    r"cudaMalloc(?:Managed|Async)?|cudaFree(?:Async)?|"
    r"cudaGraphInstantiate(?:WithFlags|WithParams)?|cudaGraphExecDestroy|"
    r"cuMemHostAlloc|cuMemAllocHost|cuMemFreeHost|"
    r"cuMemAlloc(?:_v2)?|cuMemFree(?:_v2)?|"
    r"cuMemCreate|cuMemMap|cuMemUnmap|cuMemRelease|"
    r"cuGraphInstantiate(?:WithFlags|WithParams)?|cuGraphExecDestroy"
    r")\s*\("
)

HOT_SCAN_FILES = [
    "ggml/src/ggml-cuda/allreduce.cu",
    "ggml/src/ggml-cuda/ggml-cuda.cu",
    "ggml/src/ggml-cuda/batch-copy.cu",
    "ggml/src/ggml-backend-meta.cpp",
    "src/llama-context.cpp",
    "src/llama-kv-cache.cpp",
    "src/llama-kv-cache-kpool.cpp",
    "src/llama-moe-cache.cpp",
    "src/llama-model.cpp",
]

CUDA_HOT_ALLOC_FILES = [
    "ggml/src/ggml-cuda/ggml-cuda.cu",
    "ggml/src/ggml-cuda/allreduce.cu",
    "ggml/src/ggml-cuda/batch-copy.cu",
    "ggml/src/ggml-cuda/common.cuh",
]

FSM_FORBIDDEN_HEADER_RE = re.compile(
    r"(?:^|/)(?:"
    r"ggml[^/]*\.(?:h|hpp|cuh)|"
    r"llama[^/]*\.(?:h|hpp)|"
    r"cuda[^/]*\.(?:h|hpp|cuh)|"
    r"cu(?:blas|dnn|rand|sparse|file)[^/]*\.h|"
    r"nvtx[^/]*\.h|"
    r"nccl[^/]*\.h|"
    r"hip[^/]*\.(?:h|hpp|cuh)|"
    r"sycl[^/]*\.(?:h|hpp)|"
    r"vulkan[^/]*\.(?:h|hpp)|"
    r"future"
    r")$",
    re.IGNORECASE,
)

FSM_FORBIDDEN_IDENT_RE = re.compile(
    r"\b(?:ggml_backend_\w+|llama_get_logits\w*|llama_synchronize|cuda\w*|cu[A-Z]\w*)\b"
)

FSM_STRICT_STD_HEADERS = {
    "algorithm",
    "array",
    "cassert",
    "climits",
    "cstddef",
    "cstdint",
    "cstring",
    "functional",
    "limits",
    "memory",
    "numeric",
    "optional",
    "string",
    "string_view",
    "tuple",
    "type_traits",
    "utility",
    "variant",
    "vector",
}

FSM_DISCOVERY_ROOTS = ("tools", "src", "common", "include")
FSM_DISCOVERY_EXTS = {".h", ".hpp", ".cpp", ".cc", ".def"}


def classify_alloc_graph_api(api: str) -> str:
    if api in ("cudaHostAlloc", "cudaMallocHost", "cuMemHostAlloc", "cuMemAllocHost"):
        return "pin_alloc"
    if api in ("cudaFreeHost", "cuMemFreeHost"):
        return "pin_free"
    if api.startswith(("cudaMalloc", "cuMemAlloc")):
        return "dev_alloc"
    if api.startswith(("cudaFree", "cuMemFree")):
        return "dev_free"
    if api in ("cuMemCreate", "cuMemMap", "cuMemUnmap", "cuMemRelease"):
        return "vmm"
    if api.startswith(("cudaGraphInstantiate", "cuGraphInstantiate")):
        return "graph_instantiate"
    if api in ("cudaGraphExecDestroy", "cuGraphExecDestroy"):
        return "graph_exec_destroy"
    return "unknown"


def _strip_comments_and_strings(text: str, keep_strings: bool) -> str:
    """Replace C/C++ comments (and optionally string/char literals) with spaces, preserving newlines."""
    out = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        # Line comment
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and text[i] != "\n":
                if text[i] == "\\" and i + 1 < n and text[i + 1] == "\n":
                    out.append(" \n")
                    i += 2
                else:
                    out.append(" ")
                    i += 1
            continue
        # Block comment
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            continue
        # Raw string literal R"delim(...)delim"
        if not keep_strings and ch == "R" and i + 1 < n and text[i + 1] == '"':
            j = i + 2
            while j < n and text[j] not in ("(", "\n", " ", "\t", ")", "\\"):
                j += 1
            if j < n and text[j] == "(":
                delim = text[i + 2 : j]
                end_tok = ")" + delim + '"'
                end_pos = text.find(end_tok, j + 1)
                stop = end_pos + len(end_tok) if end_pos != -1 else n
                for k in range(i, stop):
                    out.append("\n" if text[k] == "\n" else " ")
                i = stop
                continue
        # Quoted string or char literal
        if not keep_strings and ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c == quote:
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _mask_inactive_if0(text: str) -> str:
    """Blank lines inside inactive #if 0 blocks while keeping live #else / #elif branches."""
    lines = text.splitlines(keepends=True)
    # Stack entries: (is_if0_frame, currently_inactive)
    stack = []
    out = []
    for raw in lines:
        nl = "\n" if raw.endswith("\n") else ""
        stripped = raw.strip()
        m_dir = re.match(r"^#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", stripped)
        parent_inactive = any(inact for _, inact in stack)

        if m_dir:
            kw = m_dir.group(1)
            rest = m_dir.group(2).strip()
            if kw == "if":
                is_zero = bool(re.match(r"^0\s*$", rest))
                stack.append((is_zero, parent_inactive or is_zero))
                out.append((" " * (len(raw) - len(nl)) + nl) if (parent_inactive or is_zero) else raw)
                continue
            if kw in ("ifdef", "ifndef"):
                stack.append((False, parent_inactive))
                out.append((" " * (len(raw) - len(nl)) + nl) if parent_inactive else raw)
                continue
            if kw in ("else", "elif"):
                if stack:
                    was_zero, _ = stack[-1]
                    outer_inactive = any(inact for _, inact in stack[:-1])
                    if was_zero:
                        # Live #else / #elif arm of an #if 0
                        next_inact = outer_inactive or (kw == "elif" and bool(re.match(r"^0\s*$", rest)))
                        stack[-1] = (False, next_inact)
                    else:
                        next_inact = outer_inactive or (kw == "elif" and bool(re.match(r"^0\s*$", rest)))
                        stack[-1] = (False, next_inact)
                out.append((" " * (len(raw) - len(nl)) + nl) if any(inact for _, inact in stack) else raw)
                continue
            if kw == "endif":
                if stack:
                    stack.pop()
                out.append((" " * (len(raw) - len(nl)) + nl) if any(inact for _, inact in stack) else raw)
                continue

        if parent_inactive:
            out.append(" " * (len(raw) - len(nl)) + nl)
        else:
            out.append(raw)
    return "".join(out)


def mask_cpp_source(text: str) -> str:
    """Mask comments, string/char/raw literals, inactive #if 0 blocks, and line splices."""
    no_cs = _strip_comments_and_strings(text, keep_strings=False)
    active = _mask_inactive_if0(no_cs)
    # Replace line-splice backslashes with spaces so regex \s* matches across spliced lines while keeping line numbers.
    return active.replace("\\\n", " \n")


def mask_cpp_for_includes(text: str) -> str:
    """Mask comments and inactive #if 0 blocks while preserving #include string operands."""
    no_comments = _strip_comments_and_strings(text, keep_strings=True)
    return _mask_inactive_if0(no_comments)


def _line_number_at(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _is_define_line(raw_lines: list, lineno: int) -> bool:
    if 1 <= lineno <= len(raw_lines):
        return bool(re.match(r"^\s*#\s*define\b", raw_lines[lineno - 1]))
    return False


def scan_sync_calls(root: pathlib.Path, files=None):
    """Scan repo files for host-blocking synchronization call sites."""
    hits = []
    scan_list = HOT_SCAN_FILES if files is None else files
    for rel in scan_list:
        path = root / rel
        if not path.is_file():
            continue
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        raw_lines = raw_text.splitlines()
        masked = mask_cpp_source(raw_text)
        for m in SYNC_CALL_RE.finditer(masked):
            lineno = _line_number_at(masked, m.start())
            if _is_define_line(raw_lines, lineno):
                continue
            hits.append({
                "file": rel,
                "line": lineno,
                "api": m.group(1),
                "text": raw_lines[lineno - 1].strip() if lineno <= len(raw_lines) else "",
            })
    return hits


def scan_alloc_graph_calls(root: pathlib.Path, files=None):
    """Scan hot CUDA files for raw alloc/free/VMM/graph-instantiate/exec-destroy calls."""
    hits = []
    scan_list = CUDA_HOT_ALLOC_FILES if files is None else files
    for rel in scan_list:
        path = root / rel
        if not path.is_file():
            continue
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        raw_lines = raw_text.splitlines()
        masked = mask_cpp_source(raw_text)
        for m in ALLOC_GRAPH_CALL_RE.finditer(masked):
            lineno = _line_number_at(masked, m.start())
            if _is_define_line(raw_lines, lineno):
                continue
            api = m.group(1)
            hits.append({
                "file": rel,
                "line": lineno,
                "api": api,
                "op": classify_alloc_graph_api(api),
                "text": raw_lines[lineno - 1].strip() if lineno <= len(raw_lines) else "",
            })
    return hits


def check_alloc_graph_sites(evidence: dict, root: pathlib.Path, files=None):
    """Enforce exact 1-to-1 cold-path allowlist coverage for hot CUDA alloc/free/graph calls."""
    problems = []
    entries = evidence.get("alloc_graph_sites")
    if not isinstance(entries, list):
        return ["missing or non-list 'alloc_graph_sites' in evidence"]

    seen_ids = set()
    file_cache = {}
    slots = []

    for idx, site in enumerate(entries):
        tag = f"alloc_graph_sites[{idx}]"
        if not isinstance(site, dict):
            problems.append(f"{tag}: entry must be an object")
            continue
        required = ("id", "file", "line", "symbol", "api", "op", "phases", "reason")
        missing = [k for k in required if k not in site]
        if missing:
            problems.append(f"{tag}: missing {', '.join(repr(k) for k in missing)}")
            continue

        sid = site["id"]
        if sid in seen_ids:
            problems.append(f"{tag}: duplicate id {sid!r}")
        seen_ids.add(sid)

        op = site["op"]
        if op not in VALID_ALLOC_GRAPH_OPS:
            problems.append(f"{sid}: invalid op {op!r} (expected one of {sorted(VALID_ALLOC_GRAPH_OPS)})")
            continue

        expected_op = classify_alloc_graph_api(site["api"])
        if expected_op != "unknown" and op != expected_op:
            problems.append(f"{sid}: api {site['api']!r} classifies as {expected_op!r}, not {op!r}")

        phases = site["phases"]
        if not isinstance(phases, list) or not phases:
            problems.append(f"{sid}: phases must be a non-empty list of cold phases")
            continue
        bad_phases = [p for p in phases if p not in VALID_COLD_PHASES]
        if bad_phases:
            problems.append(f"{sid}: forbidden or unknown phase(s) {bad_phases!r} (allowed: {sorted(VALID_COLD_PHASES)})")
            continue

        rel = site["file"]
        line = site["line"]
        line_end = site.get("line_end", line)
        count = site.get("count", 1)
        if not isinstance(line, int) or line < 1 or not isinstance(line_end, int) or line_end < line:
            problems.append(f"{sid}: invalid line range {line!r}..{line_end!r}")
            continue
        if not isinstance(count, int) or count < 1:
            problems.append(f"{sid}: count must be a positive integer")
            continue

        fpath = root / rel
        if not fpath.is_file():
            problems.append(f"{sid}: source file {rel!r} does not exist")
            continue
        if rel not in file_cache:
            file_cache[rel] = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        lines = file_cache[rel]
        if line > len(lines):
            problems.append(f"{sid}: line {line} exceeds {rel} length ({len(lines)})")
            continue

        lo = max(0, line - 9)
        hi = min(len(lines), line_end + 8)
        window = "\n".join(lines[lo:hi])
        anchor = str(site.get("anchor", site["api"])).strip()
        if anchor and anchor not in window:
            problems.append(f"{sid}: anchor {anchor!r} not found near {rel}:{line}")

        slots.append({
            "id": sid,
            "file": rel,
            "line": line,
            "line_end": line_end,
            "api": site["api"],
            "remaining": count,
        })

    scan_files = CUDA_HOT_ALLOC_FILES if files is None else files
    for hit in scan_alloc_graph_calls(root, files=scan_files):
        matched = None
        for sl in slots:
            if sl["remaining"] > 0 and sl["file"] == hit["file"] and sl["api"] == hit["api"]:
                if (sl["line"] - 2) <= hit["line"] <= (sl["line_end"] + 2):
                    matched = sl
                    break
        if matched is None:
            problems.append(
                f"unaudited {hit['op']} call at {hit['file']}:{hit['line']} ({hit['api']}): {hit['text']}"
            )
        else:
            matched["remaining"] -= 1

    for sl in slots:
        if sl["remaining"] > 0:
            problems.append(
                f"stale alloc_graph_sites entry {sl['id']!r} ({sl['file']}:{sl['line']} {sl['api']}): "
                f"{sl['remaining']} expected call(s) not found"
            )

    return problems


def discover_fsm_files(root: pathlib.Path):
    """Find pure-CPU orchestration FSM source and contract header files in the repo."""
    found = []
    orch_dir = root / "src" / "orch-fsm"
    if orch_dir.is_dir():
        for p in sorted(orch_dir.rglob("*")):
            if p.is_file() and p.suffix in FSM_DISCOVERY_EXTS:
                found.append(p.relative_to(root).as_posix())

    for top in FSM_DISCOVERY_ROOTS:
        base = root / top
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix not in FSM_DISCOVERY_EXTS:
                continue
            name = p.name
            if name.startswith(("server-orchestration-fsm.", "server-fsm-contract.")):
                rel = p.relative_to(root).as_posix()
                if rel not in found:
                    found.append(rel)
    return found


def _check_single_fsm_file(
        root: pathlib.Path,
        rel_path: str,
        allowed_roots: set,
        strict_headers: bool,
        visited: set,
        problems: list):
    if rel_path in visited:
        return
    visited.add(rel_path)

    fpath = (root / rel_path).resolve()
    try:
        fpath.relative_to(root.resolve())
    except ValueError:
        problems.append(f"fsm firewall: {rel_path} resolves outside repository root")
        return

    if not fpath.is_file():
        problems.append(f"fsm firewall: missing source file {rel_path!r}")
        return

    raw_text = fpath.read_text(encoding="utf-8", errors="replace")
    inc_masked = mask_cpp_for_includes(raw_text)
    body_masked = mask_cpp_source(raw_text)

    for lineno, line in enumerate(inc_masked.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^#\s*include_next\b", stripped):
            problems.append(f"fsm firewall: {rel_path}:{lineno}: forbidden #include_next directive")
            continue
        if re.match(r"^(?:export\s+)?import\s+", stripped):
            problems.append(f"fsm firewall: {rel_path}:{lineno}: forbidden C++ module import")
            continue
        m_inc = re.match(r"^#\s*include\s*(.+)$", stripped)
        if not m_inc:
            continue

        operand = m_inc.group(1).strip()
        m_lit = re.match(r'^([<"])([^>"]+)[>"]$', operand)
        if not m_lit:
            problems.append(f"fsm firewall: {rel_path}:{lineno}: macro or non-literal #include {operand!r}")
            continue

        delim = m_lit.group(1)
        header = m_lit.group(2).strip().replace("\\", "/")

        if FSM_FORBIDDEN_HEADER_RE.search(header):
            problems.append(f"fsm firewall: {rel_path}:{lineno}: forbidden include {operand}")
            continue

        if delim == "<":
            if strict_headers and header not in FSM_STRICT_STD_HEADERS:
                problems.append(f"fsm firewall: {rel_path}:{lineno}: non-allowlisted system header <{header}>")
            continue

        # Quoted local include: check path escape and recursively audit target if present on disk.
        candidate = (fpath.parent / header).resolve()
        try:
            cand_rel = candidate.relative_to(root.resolve()).as_posix()
        except ValueError:
            problems.append(f"fsm firewall: {rel_path}:{lineno}: include {operand} escapes repository root")
            continue

        if FSM_FORBIDDEN_HEADER_RE.search(cand_rel):
            problems.append(f"fsm firewall: {rel_path}:{lineno}: forbidden include target {cand_rel}")
            continue

        if ".." in pathlib.PurePosixPath(header).parts:
            if strict_headers or candidate.parent not in allowed_roots:
                problems.append(f"fsm firewall: {rel_path}:{lineno}: escaping relative include {operand}")
                continue

        if strict_headers and candidate.parent not in allowed_roots:
            problems.append(f"fsm firewall: {rel_path}:{lineno}: local include {operand} outside FSM root")
            continue

        if candidate.is_file():
            _check_single_fsm_file(root, cand_rel, allowed_roots, strict_headers, visited, problems)

    for m in FSM_FORBIDDEN_IDENT_RE.finditer(body_masked):
        lineno = _line_number_at(body_masked, m.start())
        problems.append(
            f"fsm firewall: {rel_path}:{lineno}: forbidden GPU/engine symbol reference {m.group(0)!r}"
        )


def check_fsm_includes(root: pathlib.Path, fsm_files=None, strict_headers: bool = False):
    """Verify pure-CPU FSM sources never include ggml/llama/CUDA headers or reference GPU APIs."""
    problems = []
    if fsm_files is None:
        targets = discover_fsm_files(root)
    else:
        targets = []
        for f in fsm_files:
            p = pathlib.Path(f)
            if p.is_absolute():
                try:
                    targets.append(p.resolve().relative_to(root.resolve()).as_posix())
                except ValueError:
                    problems.append(f"fsm firewall: {f!r} is outside repository root")
            else:
                targets.append(p.as_posix())

    allowed_roots = {(root / t).resolve().parent for t in targets}
    visited = set()
    for rel in targets:
        _check_single_fsm_file(root, rel, allowed_roots, strict_headers, visited, problems)
    return problems, targets


def check(evidence: dict, root: pathlib.Path):
    problems = []
    required_top = ("version", "row", "build", "measured_at", "summary", "sites", "verification")
    for field in required_top:
        if field not in evidence:
            problems.append(f"missing top-level field {field!r}")
    if problems:
        return problems

    if evidence["row"] != "inkling-counter-sync":
        problems.append(f"row is {evidence['row']!r}, expected 'inkling-counter-sync'")
    if not str(evidence["build"]).strip():
        problems.append("build is empty")
    if not isinstance(evidence["sites"], list) or not evidence["sites"]:
        problems.append("sites must be a non-empty list")
        return problems

    seen_ids = set()
    counts = {"counter": 0, "kept-host-data": 0, "out-of-path": 0}
    hot_counts = {"counter": 0, "kept-host-data": 0}
    file_cache = {}
    audited_locations = {}

    for idx, site in enumerate(evidence["sites"]):
        tag = f"sites[{idx}]"
        if not isinstance(site, dict):
            problems.append(f"{tag}: entry must be an object")
            continue
        for key in ("id", "file", "line", "symbol", "api", "hot_decode_path", "disposition", "reason"):
            if key not in site:
                problems.append(f"{tag}: missing {key!r}")
        if any(k not in site for k in ("id", "file", "line", "symbol", "api", "hot_decode_path", "disposition", "reason")):
            continue

        sid = site["id"]
        if sid in seen_ids:
            problems.append(f"{tag}: duplicate id {sid!r}")
        seen_ids.add(sid)

        disp = site["disposition"]
        if disp == "barrier":
            problems.append(f"{sid}: barrier disposition remains on decode path")
            continue
        if disp not in VALID_DISPOSITIONS:
            problems.append(f"{sid}: invalid disposition {disp!r} (expected one of {sorted(VALID_DISPOSITIONS)})")
            continue

        hot = site["hot_decode_path"]
        if not isinstance(hot, bool):
            problems.append(f"{sid}: hot_decode_path must be boolean")
            continue

        if hot and disp == "out-of-path":
            problems.append(f"{sid}: hot_decode_path=true cannot have disposition 'out-of-path'")

        if disp == "kept-host-data":
            host_data = str(site.get("host_data", "")).strip()
            if not host_data:
                problems.append(f"{sid}: kept-host-data site must name the host_data read or written")

        if disp == "counter":
            mech = str(site.get("counter_mechanism", "")).strip()
            if not mech:
                problems.append(f"{sid}: counter site must describe counter_mechanism")

        rel = site["file"]
        line = site["line"]
        if not isinstance(line, int) or line < 1:
            problems.append(f"{sid}: invalid line number {line!r}")
            continue

        fpath = root / rel
        if not fpath.is_file():
            problems.append(f"{sid}: source file {rel!r} does not exist")
            continue
        if rel not in file_cache:
            file_cache[rel] = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        lines = file_cache[rel]
        if line > len(lines):
            problems.append(f"{sid}: line {line} exceeds {rel} length ({len(lines)})")
            continue

        # Verify source anchor within +-12 lines of recorded line
        lo = max(0, line - 13)
        hi = min(len(lines), line + 12)
        window = "\n".join(lines[lo:hi])
        anchor = str(site.get("anchor", site["api"])).strip()
        if anchor and anchor not in window:
            problems.append(f"{sid}: anchor {anchor!r} not found near {rel}:{line}")

        counts[disp] += 1
        if hot:
            hot_counts[disp] = hot_counts.get(disp, 0) + 1
        audited_locations.setdefault(rel, []).append((line, site.get("line_end", line)))

    if counts["counter"] == 0:
        problems.append("no ordering-only wait has disposition 'counter'")
    if hot_counts["counter"] == 0:
        problems.append("no hot_decode_path site was converted to 'counter'")

    # Cross-check against live scan of hot backend files so no host wait is silently omitted
    for hit in scan_sync_calls(root):
        if hit["file"] not in ("ggml/src/ggml-cuda/allreduce.cu", "ggml/src/ggml-cuda/ggml-cuda.cu",
                               "ggml/src/ggml-cuda/batch-copy.cu", "ggml/src/ggml-backend-meta.cpp"):
            continue
        ranges = audited_locations.get(hit["file"], [])
        covered = any((a - 5) <= hit["line"] <= (b + 5) for a, b in ranges)
        if not covered:
            problems.append(
                f"unaudited sync call at {hit['file']}:{hit['line']} ({hit['api']}): {hit['text']}"
            )

    summary = evidence["summary"]
    if not isinstance(summary, dict):
        problems.append("summary must be an object")
    else:
        for key in ("counter", "kept-host-data", "out-of-path"):
            if summary.get(key) != counts[key]:
                problems.append(f"summary[{key!r}]={summary.get(key)} disagrees with counted {counts[key]}")
        if summary.get("barrier", 0) != 0:
            problems.append(f"summary['barrier']={summary.get('barrier')} must be 0")

    verif = evidence["verification"]
    if not isinstance(verif, dict) or not verif.get("tests"):
        problems.append("verification.tests must record executed verification checks")

    if "alloc_graph_sites" in evidence:
        problems.extend(check_alloc_graph_sites(evidence, root))

    return problems


def _load_evidence(root: pathlib.Path, evidence_arg: str):
    ev_path = pathlib.Path(evidence_arg)
    if not ev_path.is_absolute():
        ev_path = root / ev_path
    return json.loads(ev_path.read_text(encoding="utf-8"))


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="judge an evidence JSON file")
    parser.add_argument("--contracts", action="store_true", help="run sync, alloc/graph, and FSM include checks")
    parser.add_argument("--alloc-check", action="store_true", help="check hot CUDA alloc/free/graph-instantiate allowlist")
    parser.add_argument("--fsm-includes", action="store_true", help="verify pure-CPU FSM include firewall")
    parser.add_argument("--fsm-files", nargs="*", default=None, help="explicit FSM files to check with --fsm-includes")
    parser.add_argument("--fsm-strict-headers", action="store_true", help="restrict FSM system includes to strict std allowlist")
    parser.add_argument("--scan", action="store_true", help="list host-blocking sync call sites in source")
    parser.add_argument("--scan-alloc", action="store_true", help="list hot CUDA alloc/free/graph call sites in source")
    parser.add_argument("--evidence", default="reports/inkling2-wait-audit.json")
    parser.add_argument("--root", default=".", help="repository root")
    args = parser.parse_args(argv)

    root = pathlib.Path(args.root).resolve()
    if args.scan:
        hits = scan_sync_calls(root)
        for h in hits:
            print(f"{h['file']}:{h['line']} [{h['api']}] {h['text']}")
        print(f"total: {len(hits)} sites")
        return 0

    if args.scan_alloc:
        hits = scan_alloc_graph_calls(root)
        for h in hits:
            print(f"{h['file']}:{h['line']} [{h['op']}:{h['api']}] {h['text']}")
        print(f"total: {len(hits)} sites")
        return 0

    if args.fsm_includes and not (args.check or args.contracts or args.alloc_check):
        problems, targets = check_fsm_includes(root, fsm_files=args.fsm_files, strict_headers=args.fsm_strict_headers)
        if problems:
            for p in problems:
                print(f"FAIL: {p}")
            return 1
        print(f"ok: {len(targets)} FSM file(s) passed include firewall")
        return 0

    if args.alloc_check and not (args.check or args.contracts):
        try:
            evidence = _load_evidence(root, args.evidence)
        except (OSError, ValueError) as exc:
            print(f"FAIL: cannot read evidence at {args.evidence}: {exc}")
            return 1
        problems = check_alloc_graph_sites(evidence, root)
        if problems:
            for p in problems:
                print(f"FAIL: {p}")
            return 1
        print(f"ok: {len(evidence.get('alloc_graph_sites', []))} audited alloc/graph sites")
        return 0

    if args.check or args.contracts:
        try:
            evidence = _load_evidence(root, args.evidence)
        except (OSError, ValueError) as exc:
            print(f"FAIL: cannot read evidence at {args.evidence}: {exc}")
            return 1
        problems = check(evidence, root)
        fsm_targets = []
        if args.contracts:
            if "alloc_graph_sites" not in evidence:
                problems.append("evidence is missing required 'alloc_graph_sites' for --contracts")
            fsm_probs, fsm_targets = check_fsm_includes(
                root, fsm_files=args.fsm_files, strict_headers=args.fsm_strict_headers
            )
            problems.extend(fsm_probs)
        if problems:
            for p in problems:
                print(f"FAIL: {p}")
            return 1
        s = evidence["summary"]
        n_alloc = len(evidence.get("alloc_graph_sites", []))
        extra = f", alloc_graph={n_alloc}, fsm_files={len(fsm_targets)}" if args.contracts else ""
        print(
            f"ok: {len(evidence['sites'])} audited sites "
            f"(counter={s['counter']}, kept-host-data={s['kept-host-data']}, "
            f"out-of-path={s['out-of-path']}, barrier=0{extra})"
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
