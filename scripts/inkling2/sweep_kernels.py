#!/usr/bin/env python3
"""Two-stage kernel hyperparameter sweep for Inkling 2 Small (Blackwell sm_120a).

Stage 1 (--mode micro):
  Fast single-GPU micro-sweep over the 4 hot Inkling 2 Small kernel families
  without loading a 264 GiB model:
    1. moe   - MOE_EXPERT_BANKS TMA (test-inkling-moe-fuse --bench-shards)
    2. dense - Dense K-quant MMQ + Stream-K + fixup (test-inkling-kquant-tile --bench-dense)
    3. fattn - Relative FlashAttention runs (test-inkling-kquant-tile --bench-fattn-rel)
    4. l2    - L2 expert warm CTA / wave caps (test-inkling-moe-fuse --bench-shards)
  Every candidate is parity-checked; writes summary.md, results.jsonl, and
  top-presets.json (ranked env dicts ready for 4-card macro-sweep).

Stage 2 (--mode macro):
  Evaluates top-presets.json plus serving/AllReduce knobs (GGML_CUDA_AR_GATHER_BLOCKS,
  GGML_CUDA_AR_COPY_CHUNK_BYTES, --prompt-step, --prompt-chunk, --draft-depth)
  on warm23 and c8-fixed via cc_turns_bench.py.
"""

from __future__ import annotations

import argparse
import http.client
import itertools
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


# Weighting for Inkling 2 Small verification + steady decode mix:
# 45 Q4_K layers + 3 Q5_K layers, covering 23-row decode, 92-row depth-3, and 184-row depth-7 verify.
MOE_ROW_WEIGHTS = {
    ("rotated-q4k-banks", 23, "uniform"): 1.0,
    ("rotated-q4k-banks", 23, "clustered"): 1.5,
    ("rotated-q4k-banks", 46, "uniform"): 1.0,
    ("rotated-q4k-banks", 46, "clustered"): 1.5,
    ("rotated-q4k-banks", 92, "uniform"): 2.0,
    ("rotated-q4k-banks", 92, "clustered"): 3.0,
    ("rotated-q4k-banks", 184, "uniform"): 1.5,
    ("rotated-q4k-banks", 184, "clustered"): 2.5,
    ("rotated-q5k-banks", 23, "uniform"): 0.10,
    ("rotated-q5k-banks", 23, "clustered"): 0.15,
    ("rotated-q5k-banks", 46, "uniform"): 0.10,
    ("rotated-q5k-banks", 46, "clustered"): 0.15,
    ("rotated-q5k-banks", 92, "uniform"): 0.20,
    ("rotated-q5k-banks", 92, "clustered"): 0.30,
    ("rotated-q5k-banks", 184, "uniform"): 0.15,
    ("rotated-q5k-banks", 184, "clustered"): 0.25,
}

# Relative share of Inkling 2 Small decode step GPU time (from PRO 6000 nsys trace).
FAMILY_WEIGHTS = {
    "moe": 0.351,
    "dense": 0.183,
    "fattn": 0.112,
    "l2": 0.008,
}


def build_grids(fast: bool) -> dict[str, list[tuple[str, list[str]]]]:
    if fast:
        return {
            "moe": [
                ("GGML_CUDA_MOE_BANKS_NARROW_MAX", ["0", "1", "4", "8"]),
                ("GGML_CUDA_MOE_BANKS_GU_WARPS", ["4", "6", "8", "9", "18"]),
                ("GGML_CUDA_MOE_BANKS_DN_WARPS", ["2", "4", "8"]),
                ("GGML_CUDA_MOE_BANKS_STAGES", ["2", "3", "4"]),
                ("GGML_CUDA_MOE_BANKS_SM_CAP", ["0", "94", "128"]),
                ("GGML_CUDA_MOE_BANKS_CTA_MULT", ["0", "1", "2", "4"]),
                ("GGML_CUDA_MOE_BANKS_WORK_THREADS", ["128", "256", "512"]),
            ],
            "dense": [
                ("GGML_CUDA_MMQ_DENSE_NCOLS", ["0", "32", "48", "64", "96", "128"]),
                ("GGML_CUDA_MMQ_STREAM_K_SM_MULT", ["0", "1", "2", "3", "4"]),
                ("GGML_CUDA_MMQ_FIXUP_WARPS", ["2", "4", "8"]),
                ("GGML_CUDA_MMQ_FEW_CLUSTER_MAX", ["0", "1", "4", "8"]),
            ],
            "fattn": [
                ("GGML_CUDA_FATTN_REL_WARPS", ["0", "2", "4", "6", "8"]),
                ("GGML_CUDA_FATTN_REL_SPLIT_K", ["0", "1", "2", "4", "8"]),
                ("GGML_CUDA_FATTN_REL_SHARED_MIN", ["0", "32", "96"]),
            ],
            "l2": [
                ("GGML_CUDA_L2_WARM_CTAS", ["0", "32", "64", "94", "188"]),
                ("GGML_CUDA_L2_WARM_K_BLOCKS", ["0", "1", "2", "4", "8"]),
            ],
        }
    return {
        "moe": [
            ("GGML_CUDA_MOE_BANKS_NARROW_MAX", ["0", "1", "2", "4", "6", "8"]),
            ("GGML_CUDA_MOE_BANKS_GU_WARPS", ["4", "6", "8", "9", "18"]),
            ("GGML_CUDA_MOE_BANKS_DN_WARPS", ["2", "4", "8"]),
            ("GGML_CUDA_MOE_BANKS_STAGES", ["2", "3", "4"]),
            ("GGML_CUDA_MOE_BANKS_SM_CAP", ["0", "64", "94", "128", "188"]),
            ("GGML_CUDA_MOE_BANKS_CTA_MULT", ["0", "1", "2", "3", "4"]),
            ("GGML_CUDA_MOE_BANKS_WORK_THREADS", ["128", "256", "512"]),
        ],
        "dense": [
            ("GGML_CUDA_MMQ_DENSE_NCOLS", ["0", "32", "48", "64", "96", "128"]),
            ("GGML_CUDA_MMQ_STREAM_K_SM_MULT", ["0", "1", "2", "3", "4"]),
            ("GGML_CUDA_MMQ_FIXUP_WARPS", ["2", "4", "8"]),
            ("GGML_CUDA_MMQ_FEW_CLUSTER_MAX", ["0", "1", "2", "4", "8"]),
        ],
        "fattn": [
            ("GGML_CUDA_FATTN_REL_WARPS", ["0", "2", "4", "6", "8"]),
            ("GGML_CUDA_FATTN_REL_SPLIT_K", ["0", "1", "2", "4", "8", "16"]),
            ("GGML_CUDA_FATTN_REL_SHARED_MIN", ["0", "16", "32", "64", "96"]),
        ],
        "l2": [
            ("GGML_CUDA_L2_WARM_CTAS", ["0", "32", "64", "94", "188"]),
            ("GGML_CUDA_L2_WARM_K_BLOCKS", ["0", "1", "2", "4", "8"]),
        ],
    }


def base_env(gpu: int, extra: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # Remove swept knobs from inherited environment so baseline is pure defaults.
    for family_knobs in build_grids(False).values():
        for k, _ in family_knobs:
            env.pop(k, None)
    env["GGML_CUDA_MMQ_TMA"] = "1"
    env.update({k: str(v) for k, v in extra.items()})
    return env


def run_cmd(cmd: list[str], env: dict[str, str], timeout_s: int = 300) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return -1, out, err + f"\nTIMEOUT after {timeout_s}s", time.monotonic() - t0


def parse_bench_shards(stdout: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    weighted_sum = 0.0
    weight_total = 0.0
    pat = re.compile(
        r"^(rotated-q[45]k-banks)\s+(\d+)\s+(uniform|clustered)\s+(\d+)\s+"
        r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)"
    )
    for line in stdout.splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        layout, rows_s, routes = m.group(1), int(m.group(2)), m.group(3)
        mean_max_us = float(m.group(5))
        mean_rank_us = float(m.group(6))
        key = f"{layout}_r{rows_s}_{routes}"
        metrics[key] = mean_max_us
        metrics[key + "_rank"] = mean_rank_us
        w = MOE_ROW_WEIGHTS.get((layout, rows_s, routes), 0.0)
        if w > 0.0:
            weighted_sum += w * mean_max_us
            weight_total += w
    if weight_total > 0.0:
        metrics["score_us"] = weighted_sum / weight_total
    return metrics


def parse_kv_lines(stdout: str, prefix: str) -> tuple[bool, dict[str, float]]:
    metrics: dict[str, float] = {}
    all_ok = True
    count = 0
    decode_us = 0.0
    all_us = 0.0
    worst_nmse = 0.0
    for line in stdout.splitlines():
        s = line.strip()
        if not s.startswith(prefix + " "):
            continue
        count += 1
        parts = s.split()
        status = parts[-1]
        if status != "ok":
            all_ok = False
        kv: dict[str, str] = {}
        for tok in parts[1:-1]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        label = kv.get("label", f"case_{count}")
        us = float(kv.get("us", "0.0"))
        nmse = float(kv.get("nmse", "1.0"))
        metrics[label + "_us"] = us
        worst_nmse = max(worst_nmse, nmse)
        all_us += us
        if prefix == "DENSE":
            n_val = int(kv.get("N", "0"))
            if n_val <= 92:
                decode_us += us
        else:
            if label.startswith("e4m3_"):
                decode_us += us
    if count == 0:
        return False, {}
    metrics["worst_nmse"] = worst_nmse
    metrics["all_us"] = all_us
    metrics["score_us"] = decode_us if decode_us > 0.0 else all_us
    return all_ok, metrics


def eval_moe(
    engine_dir: Path,
    gpu: int,
    knob_env: dict[str, str],
    trials: int,
    check_parity: bool,
    extra_base: dict[str, str] | None = None,
) -> dict[str, Any]:
    merged = dict(extra_base or {})
    merged.update(knob_env)
    env = base_env(gpu, merged)
    parity_ok = True
    parity_err = ""
    if check_parity:
        tile_bin = engine_dir / "test-inkling-kquant-tile"
        rc_p, out_p, err_p, _ = run_cmd([str(tile_bin), "--rotated", "0", "banks"], env, timeout_s=180)
        if rc_p != 0 or "FAIL" in out_p:
            parity_ok = False
            parity_err = (err_p or out_p)[-400:]
    fuse_bin = engine_dir / "test-inkling-moe-fuse"
    cmd = [str(fuse_bin), "--bench-shards", "--banks-only", "--no-prefill", "--trials", str(trials)]
    rc, out, err, wall = run_cmd(cmd, env, timeout_s=300)
    metrics = parse_bench_shards(out) if rc == 0 else {}
    ok = parity_ok and rc == 0 and "score_us" in metrics
    return {
        "ok": ok,
        "parity_ok": parity_ok,
        "rc": rc,
        "wall_s": round(wall, 2),
        "score_us": metrics.get("score_us"),
        "metrics": metrics,
        "error": parity_err if not parity_ok else (err[-400:] if not ok else ""),
    }


def eval_dense(engine_dir: Path, gpu: int, knob_env: dict[str, str], iters: int) -> dict[str, Any]:
    env = base_env(gpu, knob_env)
    tile_bin = engine_dir / "test-inkling-kquant-tile"
    rc, out, err, wall = run_cmd([str(tile_bin), "--bench-dense", str(iters)], env, timeout_s=240)
    parity_ok, metrics = parse_kv_lines(out, "DENSE")
    ok = rc == 0 and parity_ok and "score_us" in metrics
    return {
        "ok": ok,
        "parity_ok": parity_ok,
        "rc": rc,
        "wall_s": round(wall, 2),
        "score_us": metrics.get("score_us"),
        "metrics": metrics,
        "error": (err or out)[-400:] if not ok else "",
    }


def eval_fattn(engine_dir: Path, gpu: int, knob_env: dict[str, str], iters: int) -> dict[str, Any]:
    env = base_env(gpu, knob_env)
    tile_bin = engine_dir / "test-inkling-kquant-tile"
    rc, out, err, wall = run_cmd([str(tile_bin), "--bench-fattn-rel", str(iters)], env, timeout_s=240)
    parity_ok, metrics = parse_kv_lines(out, "FATTN_REL")
    ok = rc == 0 and parity_ok and "score_us" in metrics
    return {
        "ok": ok,
        "parity_ok": parity_ok,
        "rc": rc,
        "wall_s": round(wall, 2),
        "score_us": metrics.get("score_us"),
        "metrics": metrics,
        "error": (err or out)[-400:] if not ok else "",
    }


def env_key(d: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((k, str(v)) for k, v in d.items()))


def sweep_family(
    family: str,
    grid: list[tuple[str, list[str]]],
    eval_fn,
    log_fp,
    max_combos: int = 8,
) -> dict[str, Any]:
    seen: dict[tuple[tuple[str, str], ...], dict[str, Any]] = {}
    records: list[dict[str, Any]] = []

    def run_one(tag: str, cand: dict[str, str]) -> dict[str, Any]:
        k = env_key(cand)
        if k in seen:
            return seen[k]
        res = eval_fn(cand)
        rec = {"family": family, "tag": tag, "env": dict(cand), **res}
        seen[k] = rec
        records.append(rec)
        log_fp.write(json.dumps(rec) + "\n")
        log_fp.flush()
        status = "OK" if rec["ok"] else "FAIL"
        score_s = f"{rec['score_us']:.2f} us" if rec["score_us"] is not None else "n/a"
        print(f"[{family}] {tag:38s} -> {score_s:>12s}  {status}  ({rec['wall_s']:.1f}s)", flush=True)
        return rec

    base = run_one("baseline", {})
    base_score = base["score_us"]

    # Stage 1: coordinate sweep one knob at a time from baseline.
    default_vals = {"GGML_CUDA_MOE_BANKS_NARROW_MAX": "8"}
    knob_winners: list[tuple[float, str, list[str]]] = []
    for knob, values in grid:
        default_v = default_vals.get(knob, "0")
        cand_scores: list[tuple[float, str]] = []
        for val in values:
            rec = run_one(f"{knob}={val}", {knob: val})
            if val != default_v and rec["ok"] and rec["score_us"] is not None:
                cand_scores.append((rec["score_us"], val))
        cand_scores.sort(key=lambda x: x[0])
        if base_score is not None:
            better = [(sc, v) for sc, v in cand_scores if sc < base_score * 0.995]
            if better:
                knob_winners.append((better[0][0], knob, [v for _, v in better[:2]]))

    # Rank winning knobs by largest speedup so Stage 2 always combines highest-impact knobs.
    knob_winners.sort(key=lambda x: x[0])

    # Stage 2: top cross-combinations of winning knobs.
    if len(knob_winners) >= 2:
        # Always test greedy merge of #1 winner per knob.
        greedy = {knob: vals[0] for _, knob, vals in knob_winners}
        run_one("combo_greedy_top1", greedy)

        # Also explore bounded Cartesian product of top-3 highest-impact knobs.
        top_knobs = knob_winners[:3]
        combos = list(itertools.product(*[vals for _, _, vals in top_knobs]))
        for idx, vals in enumerate(combos[:max_combos]):
            cand = {top_knobs[i][1]: vals[i] for i in range(len(top_knobs))}
            run_one(f"combo_{idx}", cand)

    def is_noop_env(env_d: dict[str, str]) -> bool:
        return bool(env_d) and all(str(v) == default_vals.get(k, "0") for k, v in env_d.items())

    valid = [r for r in records if r["ok"] and r["score_us"] is not None and not is_noop_env(r["env"])]
    valid.sort(key=lambda r: r["score_us"])
    best = valid[0] if valid else base
    gain_pct = 0.0
    if base_score and best.get("score_us"):
        gain_pct = 100.0 * (base_score - best["score_us"]) / base_score

    return {
        "family": family,
        "baseline": base,
        "best": best,
        "gain_pct": round(gain_pct, 2),
        "records": records,
    }


def write_micro_outputs(out_dir: Path, family_results: dict[str, dict[str, Any]]) -> None:
    # Build ranked presets for 4-card macro-sweep.
    presets: list[dict[str, Any]] = [
        {"name": "baseline", "env": {}, "estimated_gain_pct": 0.0, "notes": "d145c6940 defaults"},
    ]
    merged_all: dict[str, str] = {}
    est_total = 0.0
    for fam in ("moe", "dense", "fattn", "l2"):
        fr = family_results.get(fam)
        if not fr:
            continue
        best_env = fr["best"]["env"]
        gain = fr["gain_pct"]
        if best_env and gain > 0.2:
            merged_all.update(best_env)
            est_total += gain * FAMILY_WEIGHTS[fam]

    seen_presets = {env_key({})}
    def add_preset(name: str, env_d: dict[str, str], est_pct: float, notes: str) -> None:
        k = env_key(env_d)
        if k in seen_presets:
            return
        seen_presets.add(k)
        presets.append({
            "name": name,
            "env": dict(sorted(env_d.items())),
            "estimated_gain_pct": round(est_pct, 2),
            "notes": notes,
        })

    if merged_all:
        add_preset("best_all", merged_all, est_total, "merged best knobs across all swept families")

    moe_dense: dict[str, str] = {}
    moe_dense_est = 0.0
    for fam in ("moe", "dense"):
        fr = family_results.get(fam)
        if fr and fr["best"]["env"] and fr["gain_pct"] > 0.2:
            moe_dense.update(fr["best"]["env"])
            moe_dense_est += fr["gain_pct"] * FAMILY_WEIGHTS[fam]
    if moe_dense:
        add_preset("best_moe_dense", moe_dense, moe_dense_est, "merged best MOE_EXPERT_BANKS + dense MMQ")

    for fam in ("moe", "dense", "fattn", "l2"):
        fr = family_results.get(fam)
        if not fr:
            continue
        if fr["best"]["env"] and fr["gain_pct"] > 0.2:
            add_preset(
                f"best_{fam}",
                fr["best"]["env"],
                fr["gain_pct"] * FAMILY_WEIGHTS[fam],
                f"{fam} best ({fr['gain_pct']:+.2f}% micro)",
            )
        # Also include runner-up if distinct and positive.
        valid = sorted(
            [r for r in fr["records"] if r["ok"] and r["score_us"] is not None],
            key=lambda r: r["score_us"],
        )
        base_sc = fr["baseline"].get("score_us")
        for r in valid[1:3]:
            if base_sc and r["score_us"] < base_sc * 0.995 and r["env"]:
                g = 100.0 * (base_sc - r["score_us"]) / base_sc
                add_preset(
                    f"alt_{fam}_{r['tag']}",
                    r["env"],
                    g * FAMILY_WEIGHTS[fam],
                    f"{fam} runner-up ({g:+.2f}% micro)",
                )

    presets_path = out_dir / "top-presets.json"
    presets_path.write_text(json.dumps(presets, indent=2) + "\n", encoding="utf-8")

    # Write human-readable summary.md (strictly ASCII).
    lines = [
        "# Inkling 2 Small Kernel Hyperparameter Micro-Sweep",
        "",
        "## Family Summary",
        "",
        "| Family | Baseline (us) | Best (us) | Micro Gain | Best Env | Parity |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for fam, fr in family_results.items():
        b_us = fr["baseline"].get("score_us")
        best = fr["best"]
        best_us = best.get("score_us")
        b_s = f"{b_us:.2f}" if b_us is not None else "n/a"
        m_s = f"{best_us:.2f}" if best_us is not None else "n/a"
        env_s = " ".join(f"{k}={v}" for k, v in sorted(best["env"].items())) or "(default)"
        par_s = "ok" if best.get("parity_ok") else "FAIL"
        lines.append(f"| {fam} | {b_s} | {m_s} | {fr['gain_pct']:+.2f}% | `{env_s}` | {par_s} |")

    lines += ["", "## Top Presets (`top-presets.json`)", ""]
    for p in presets:
        env_s = " ".join(f"{k}={v}" for k, v in p["env"].items()) or "(default)"
        lines.append(f"- **{p['name']}** (est. step gain `{p['estimated_gain_pct']:+.2f}%`): `{env_s}` -- {p['notes']}")

    for fam, fr in family_results.items():
        lines += [
            "",
            f"## Details: {fam}",
            "",
            "| Candidate | Score (us) | vs Base | Parity | Wall (s) | Env |",
            "| --- | ---: | ---: | --- | ---: | --- |",
        ]
        b_us = fr["baseline"].get("score_us")
        ranked = sorted(
            fr["records"],
            key=lambda r: (not r["ok"], r["score_us"] if r["score_us"] is not None else 1e18),
        )
        for r in ranked:
            sc = r.get("score_us")
            sc_s = f"{sc:.2f}" if sc is not None else "FAIL"
            delta_s = f"{100.0 * (b_us - sc) / b_us:+.2f}%" if (b_us and sc is not None) else "n/a"
            par_s = "ok" if r.get("parity_ok") else "FAIL"
            env_s = " ".join(f"{k}={v}" for k, v in sorted(r["env"].items())) or "(default)"
            lines.append(f"| {r['tag']} | {sc_s} | {delta_s} | {par_s} | {r['wall_s']:.1f} | `{env_s}` |")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_micro(args: argparse.Namespace) -> int:
    engine_dir = Path(args.engine_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fuse_bin = engine_dir / "test-inkling-moe-fuse"
    tile_bin = engine_dir / "test-inkling-kquant-tile"
    for b in (fuse_bin, tile_bin):
        if not b.is_file():
            print(f"ERROR: missing test binary: {b}", file=sys.stderr)
            return 2

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    grids = build_grids(args.fast)
    trials = 8 if args.fast else args.trials
    iters = 8 if args.fast else args.iters

    results: dict[str, dict[str, Any]] = {}
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as log_fp:
        for fam in families:
            if fam not in grids:
                print(f"ERROR: unknown family {fam!r}", file=sys.stderr)
                return 2
            print(f"\n=== Sweeping family: {fam} (fast={args.fast}) ===", flush=True)
            if fam == "moe":
                eval_fn = lambda cand: eval_moe(engine_dir, args.gpu, cand, trials, check_parity=True)
            elif fam == "dense":
                eval_fn = lambda cand: eval_dense(engine_dir, args.gpu, cand, iters)
            elif fam == "fattn":
                eval_fn = lambda cand: eval_fattn(engine_dir, args.gpu, cand, iters)
            elif fam == "l2":
                eval_fn = lambda cand: eval_moe(
                    engine_dir,
                    args.gpu,
                    cand,
                    trials,
                    check_parity=True,
                    extra_base={"GGML_CUDA_L2_EXPERT_WARM": "1"},
                )
            else:
                continue
            results[fam] = sweep_family(fam, grids[fam], eval_fn, log_fp, max_combos=4 if args.fast else 8)

    write_micro_outputs(out_dir, results)
    print(f"\nWrote {out_dir / 'summary.md'} and {out_dir / 'top-presets.json'}", flush=True)
    return 0


def port_is_open(host: str, port: int, timeout_s: float = 0.5) -> bool:
    """Return True if a TCP listener is already accepting connections on host:port."""
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def wait_server_ready(
    url: str,
    timeout_s: int = 300,
    proc: subprocess.Popen | None = None,
    poll_interval: float = 1.0,
) -> tuple[bool, str | None]:
    deadline = time.monotonic() + timeout_s
    health = url.rstrip("/") + "/health"
    while True:
        if proc is not None and proc.poll() is not None:
            return False, f"candidate server exited early with code {proc.returncode}"
        try:
            with urllib.request.urlopen(health, timeout=2.0) as resp:
                if resp.status == 200:
                    if proc is not None and proc.poll() is not None:
                        return False, f"candidate server exited early with code {proc.returncode}"
                    return True, None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError):
            pass
        if proc is not None and proc.poll() is not None:
            return False, f"candidate server exited early with code {proc.returncode}"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, f"server failed readiness check within {timeout_s}s"
        time.sleep(min(poll_interval, remaining))


def resolve_server_bin(engine_dir: Path) -> Path:
    """Resolve llama-server binary path from --engine-dir (bin dir or repo/build root)."""
    for cand in (
        engine_dir / "llama-server",
        engine_dir / "bin" / "llama-server",
        engine_dir / "build" / "bin" / "llama-server",
    ):
        if cand.is_file():
            return cand
    return engine_dir / "llama-server"


def extract_tuned_from_extra_args(extra_args: list[str]) -> tuple[Path | None, list[str]]:
    """Extract --tuned path (last wins) from extra serve.py args and return (tuned_path, remaining_args)."""
    base_tuned: Path | None = None
    filtered: list[str] = []
    i = 0
    while i < len(extra_args):
        tok = extra_args[i]
        if tok == "--tuned" and i + 1 < len(extra_args):
            base_tuned = Path(extra_args[i + 1])
            i += 2
            continue
        if tok.startswith("--tuned="):
            base_tuned = Path(tok.split("=", 1)[1])
            i += 1
            continue
        filtered.append(tok)
        i += 1
    return base_tuned, filtered


def resolve_default_tuned_path(serve_script: str | Path) -> Path | None:
    """Return tuned.json beside serve_script (matching serve.TUNED) when present."""
    script_path = Path(serve_script)
    base_dir = script_path.resolve().parent if script_path.exists() else Path(__file__).resolve().parent
    cand = base_dir / "tuned.json"
    return cand if cand.is_file() else None


def _effective_profile_name(args: argparse.Namespace, extra_tokens: list[str]) -> str:
    profile_name = args.profile or "tensor-4"
    i = 0
    while i < len(extra_tokens):
        tok = extra_tokens[i]
        if tok == "--profile" and i + 1 < len(extra_tokens):
            profile_name = extra_tokens[i + 1]
            i += 2
            continue
        if tok.startswith("--profile="):
            profile_name = tok.split("=", 1)[1]
            i += 1
            continue
        i += 1
    return profile_name


def write_trial_tuned_file(
    out_dir: Path,
    trial_name: str,
    profile_name: str,
    env_overrides: dict[str, Any],
    base_tuned_path: Path | None = None,
) -> Path:
    """Write merged base --tuned JSON plus trial GGML_*/LLAMA_* env overrides to a temp JSON for serve.py."""
    payload: dict[str, Any] = {}
    if base_tuned_path is not None and base_tuned_path.exists():
        text = base_tuned_path.read_text(encoding="utf-8")
        if text.strip():
            loaded = json.loads(text)
            if isinstance(loaded, dict):
                payload = dict(loaded)
    profile_cfg = dict(payload.get(profile_name, {})) if isinstance(payload.get(profile_name), dict) else {}
    profile_cfg.update({str(k): str(v) for k, v in env_overrides.items()})
    payload[profile_name] = profile_cfg
    fd, path_str = tempfile.mkstemp(prefix=f".{trial_name}_tuned_", suffix=".json", dir=str(out_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=1, sort_keys=True)
            fp.write("\n")
    except Exception:
        Path(path_str).unlink(missing_ok=True)
        raise
    return Path(path_str)


def build_macro_trials(
    presets: list[dict[str, Any]],
    max_presets: int,
    ar_blocks: list[str],
    ar_chunks: list[str],
    prompt_steps: list[str],
    prompt_chunks: list[str],
    draft_depths: list[str],
) -> list[dict[str, Any]]:
    trials: list[dict[str, Any]] = []
    # Stage A: evaluate every kernel preset from top-presets.json with default serving args.
    for p in presets[:max_presets]:
        trials.append({
            "name": f"preset_{p['name']}",
            "env": dict(p["env"]),
            "serve_extra": [],
        })
    # Stage B: sweep AR and serving knobs around the top non-baseline preset (or baseline).
    anchor_env = dict(presets[1]["env"]) if len(presets) > 1 else {}
    for v in ar_blocks:
        trials.append({"name": f"ar_gather_{v}", "env": {**anchor_env, "GGML_CUDA_AR_GATHER_BLOCKS": v}, "serve_extra": []})
    for v in ar_chunks:
        trials.append({"name": f"ar_chunk_{v}", "env": {**anchor_env, "GGML_CUDA_AR_COPY_CHUNK_BYTES": v}, "serve_extra": []})
    for v in prompt_steps:
        trials.append({"name": f"prompt_step_{v}", "env": dict(anchor_env), "serve_extra": ["--prompt-step", v]})
    for v in prompt_chunks:
        trials.append({"name": f"prompt_chunk_{v}", "env": dict(anchor_env), "serve_extra": ["--prompt-chunk", v]})
    for v in draft_depths:
        trials.append({"name": f"draft_depth_{v}", "env": dict(anchor_env), "serve_extra": ["--draft-depth", v]})
    return trials


def build_macro_commands(
    args: argparse.Namespace,
    trial: dict[str, Any],
    workloads: list[str],
    out_dir: Path,
    tuned_path: Path | None = None,
) -> tuple[list[str], list[tuple[str, list[str], Path]]]:
    serve_cmd = [
        sys.executable,
        args.serve_script,
        "--server", str(resolve_server_bin(Path(args.engine_dir))),
        "--port", str(args.port),
    ]
    if args.profile:
        serve_cmd += ["--profile", args.profile]
    if tuned_path is not None:
        serve_cmd += ["--tuned", str(tuned_path)]
    if args.model:
        serve_cmd += ["--model", args.model]
    if args.extra_serve_args:
        extra_tokens = shlex.split(args.extra_serve_args)
        if tuned_path is not None:
            _, extra_tokens = extract_tuned_from_extra_args(extra_tokens)
        serve_cmd += extra_tokens
    serve_cmd += trial["serve_extra"]

    bench_cmds = []
    for wl in workloads:
        wl_out = out_dir / f"{trial['name']}_{wl}.json"
        bench_cmds.append((
            wl,
            [
                sys.executable,
                args.bench_script,
                "--url", f"http://127.0.0.1:{args.port}",
                "--workload", wl,
                "--out", str(wl_out),
            ],
            wl_out,
        ))
    return serve_cmd, bench_cmds


def run_macro(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    presets_path = Path(args.presets).resolve()
    presets = json.loads(presets_path.read_text(encoding="utf-8"))

    # Optional macro-level serving and AllReduce sweeps layered on top of top-presets.json.
    ar_blocks = [x.strip() for x in args.ar_gather_blocks.split(",") if x.strip()]
    ar_chunks = [x.strip() for x in args.ar_chunk_bytes.split(",") if x.strip()]
    prompt_steps = [x.strip() for x in args.prompt_steps.split(",") if x.strip()]
    prompt_chunks = [x.strip() for x in args.prompt_chunks.split(",") if x.strip()]
    draft_depths = [x.strip() for x in args.draft_depths.split(",") if x.strip()]
    workloads = [x.strip() for x in args.workloads.split(",") if x.strip()]

    trials = build_macro_trials(
        presets, args.max_presets, ar_blocks, ar_chunks, prompt_steps, prompt_chunks, draft_depths
    )
    extra_tokens = shlex.split(args.extra_serve_args) if args.extra_serve_args else []
    explicit_tuned, _ = extract_tuned_from_extra_args(extra_tokens)
    base_tuned_path = explicit_tuned if explicit_tuned is not None else resolve_default_tuned_path(args.serve_script)
    profile_name = _effective_profile_name(args, extra_tokens)

    macro_log = out_dir / "macro-results.jsonl"
    summary_rows: list[dict[str, Any]] = []
    with macro_log.open("w", encoding="utf-8") as log_fp:
        for t in trials:
            if args.dry_run:
                serve_cmd, bench_cmds = build_macro_commands(args, t, workloads, out_dir)
                env_s = " ".join(f"{k}={v}" for k, v in sorted(t["env"].items()))
                print(f"[DRY-RUN] {t['name']}: env=({env_s}) serve={' '.join(serve_cmd)}")
                for wl, bcmd, _ in bench_cmds:
                    print(f"          bench[{wl}]: {' '.join(bcmd)}")
                continue

            wl_results: dict[str, Any] = {}
            ok = False
            if port_is_open("127.0.0.1", args.port):
                wl_results["error"] = f"port 127.0.0.1:{args.port} is already in use before server launch"
                rec = {"name": t["name"], "ok": False, "env": t["env"], "serve_extra": t["serve_extra"], "workloads": wl_results}
                summary_rows.append(rec)
                log_fp.write(json.dumps(rec) + "\n")
                log_fp.flush()
                print(f"[macro] {t['name']} -> FAIL ({wl_results['error']})", flush=True)
                continue

            # serve.py strips inherited GGML_*/LLAMA_* env vars; pass merged overrides via per-trial --tuned JSON.
            tuned_path = write_trial_tuned_file(
                out_dir, t["name"], profile_name, t["env"], base_tuned_path=base_tuned_path
            )
            serve_cmd, bench_cmds = build_macro_commands(args, t, workloads, out_dir, tuned_path=tuned_path)
            base_env = os.environ.copy()
            srv_log = (out_dir / f"{t['name']}_server.log").open("w", encoding="utf-8")
            proc = None
            try:
                proc = subprocess.Popen(serve_cmd, env=base_env, stdout=srv_log, stderr=subprocess.STDOUT)
                ready, ready_err = wait_server_ready(
                    f"http://127.0.0.1:{args.port}", timeout_s=args.server_timeout, proc=proc
                )
                if ready:
                    ok = True
                    for wl, bcmd, wl_out in bench_cmds:
                        wl_out.unlink(missing_ok=True)
                        rc, out, err, wall = run_cmd(bcmd, base_env, timeout_s=args.bench_timeout)
                        parsed: dict[str, Any] = {}
                        parse_err: str | None = None
                        if not wl_out.is_file():
                            parse_err = f"missing workload report: {wl_out.name}"
                        else:
                            try:
                                loaded = json.loads(wl_out.read_text(encoding="utf-8"))
                            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                                parse_err = f"malformed workload report JSON: {exc}"
                            else:
                                if not isinstance(loaded, dict) or not loaded:
                                    parse_err = "empty or non-object workload report JSON"
                                else:
                                    parsed = loaded
                        wl_entry: dict[str, Any] = {
                            "rc": rc, "wall_s": round(wall, 1), "data": parsed, "stderr": err[-300:],
                        }
                        if parse_err is not None:
                            wl_entry["error"] = parse_err
                        wl_results[wl] = wl_entry
                        if rc != 0 or parse_err is not None:
                            ok = False
                else:
                    wl_results["error"] = ready_err or "server failed readiness check"
            finally:
                if proc is not None and proc.poll() is None:
                    proc.send_signal(signal.SIGTERM)
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                srv_log.close()
                tuned_path.unlink(missing_ok=True)

            rec = {"name": t["name"], "ok": ok, "env": t["env"], "serve_extra": t["serve_extra"], "workloads": wl_results}
            summary_rows.append(rec)
            log_fp.write(json.dumps(rec) + "\n")
            log_fp.flush()
            print(f"[macro] {t['name']} -> {'OK' if ok else 'FAIL'}", flush=True)

    if not args.dry_run:
        md = ["# Inkling 2 Small 4-Card Macro-Sweep", "", "| Trial | Status | Env | Serve Extra |", "| --- | --- | --- | --- |"]
        for r in summary_rows:
            env_s = " ".join(f"{k}={v}" for k, v in sorted(r["env"].items())) or "(default)"
            ex_s = " ".join(r["serve_extra"]) or "(default)"
            md.append(f"| {r['name']} | {'ok' if r['ok'] else 'FAIL'} | `{env_s}` | `{ex_s}` |")
        (out_dir / "macro-summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        if any(not r["ok"] for r in summary_rows):
            return 1
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inkling 2 Small kernel hyperparameter micro/macro sweep")
    p.add_argument("--mode", choices=["micro", "macro"], default="micro")
    p.add_argument("--engine-dir", required=True, help="Directory containing built llama.cpp binaries")
    p.add_argument("--out", required=True, help="Output directory for results and presets")
    p.add_argument("--gpu", type=int, default=0, help="CUDA device index for micro-sweep")
    p.add_argument("--fast", action="store_true", help="Fast verification mode (fewer trials/iters)")
    p.add_argument("--families", default="moe,dense,fattn,l2", help="Comma-separated families to sweep")
    p.add_argument("--trials", type=int, default=24, help="Trials per shard shape in MOE micro-sweep")
    p.add_argument("--iters", type=int, default=20, help="Iterations per shape in dense/fattn micro-sweep")

    # Macro-sweep options (for pro6000-4x).
    p.add_argument("--presets", default="", help="Path to top-presets.json for --mode macro")
    p.add_argument("--max-presets", type=int, default=6, help="Max presets from top-presets.json to test")
    p.add_argument("--serve-script", default="scripts/inkling2/serve.py", help="Server launcher script")
    p.add_argument("--bench-script", default="scripts/inkling2/cc_turns_bench.py", help="Path to cc_turns_bench.py")
    p.add_argument("--profile", default="", help="Profile name passed to serve.py")
    p.add_argument("--model", default="", help="Optional model path passed to serve.py")
    p.add_argument("--port", type=int, default=8080, help="Server HTTP port for macro-sweep")
    p.add_argument("--workloads", default="warm23,c8-fixed", help="Comma-separated cc_turns_bench workloads")
    p.add_argument("--ar-gather-blocks", default="4,8,12,16", help="GGML_CUDA_AR_GATHER_BLOCKS values")
    p.add_argument("--ar-chunk-bytes", default="0,65536,131072,262144", help="GGML_CUDA_AR_COPY_CHUNK_BYTES values")
    p.add_argument("--prompt-steps", default="512,1024,2048", help="--prompt-step values")
    p.add_argument("--prompt-chunks", default="64,128,256", help="--prompt-chunk values")
    p.add_argument("--draft-depths", default="2,3,4", help="--draft-depth values")
    p.add_argument("--extra-serve-args", default="", help="Extra flags passed to serve.py")
    p.add_argument("--server-timeout", type=int, default=300, help="Seconds to wait for llama-server /health")
    p.add_argument("--bench-timeout", type=int, default=900, help="Seconds per cc_turns_bench workload")
    p.add_argument("--dry-run", action="store_true", help="Print macro-sweep commands without launching")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.mode == "micro":
        return run_micro(args)
    if not args.presets:
        print("ERROR: --presets is required for --mode macro", file=sys.stderr)
        return 2
    return run_macro(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
