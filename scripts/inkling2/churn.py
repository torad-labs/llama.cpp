#!/usr/bin/env python3
"""More conversations than slots, with idle gaps between turns: time to first token on return, and stream gaps.

  churn.py --url http://127.0.0.1:8103 --conversations 80 --seconds 900 [--log server.log] [--out churn.json]

Every conversation shares one system prompt, opens with a first message of its own size (log-uniform between
--prompt-min and --prompt-max tokens), and after each reply waits a random idle gap before its next turn. With
--slot-idle-offload set on the server, idle slots go to host RAM and come back on return.

Each turn is classed from the server's own timings and log:
  cold      the first turn of a conversation
  restored  a later turn whose history came back from the host cache (a cache_restore line with its tokens)
  resident  a later turn whose history was still in the pool
  reread    a later turn that read its history again
Stream gaps are the times between streamed chunks after the first. A gap is "in transfer" when an offload or a
restore logged by the server overlaps it; the two sets are counted apart. A 503 is retried after its Retry-After.
A request that streamed tokens and then failed is counted as a failure of a decoding request.
"""
import argparse
from contextlib import nullcontext
import http.client
import json
import math
import random
import re
import statistics
import threading
import time
import urllib.parse

WORDS = ("the of and a to in is that it was for on are as with his they at be this from have or by one had not but what all "
         "were when we there can an your which their said if do will each about how up out them then she many some so these "
         "would other into has more her two like him see time could no make than first been its who now people my made over "
         "did down only way find use may water long little very after words called just where most know river mountain "
         "garden window letter morning stone bridge market quiet season harvest lantern copper village meadow harbor").split()
LINE = re.compile(r"(slot_offload|cache_restore) .*?slot=(-?\d+) tokens=(\d+) bytes=(\d+).*?elapsed_ms=([\d.]+)")


def filler(rng, n_tokens):
    if n_tokens <= 0:
        return ""
    out, n = [], 0
    while n < n_tokens:
        k = min(rng.randrange(8, 22), max(1, n_tokens - n))
        s = " ".join(rng.choices(WORDS, k=k))
        out.append(s[0].upper() + s[1:] + ".")
        n += k + 1
    return " ".join(out)


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(math.ceil(q * len(xs))) - 1)]


class Tail(threading.Thread):
    """Offload and restore lines of the server log, stamped with the time they were read."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.events, self.stop = path, [], False

    def run(self):
        with open(self.path, "rb") as f:
            f.seek(0, 2)
            buf = b""
            while not self.stop:
                chunk = f.read()
                if not chunk:
                    time.sleep(0.02)
                    continue
                now = time.time()
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for raw in lines:
                    m = LINE.search(raw.decode(errors="replace"))
                    if m:
                        ms = float(m[5])
                        self.events.append({"kind": "offload" if m[1] == "slot_offload" else "restore", "slot": int(m[2]),
                                            "tokens": int(m[3]), "bytes": int(m[4]), "ms": ms,
                                            "t0": now - ms / 1000, "t1": now})


def chat(url, body, timeout):
    """One streamed request: (status, error, first-chunk time, chunk times, timings)."""
    conn = http.client.HTTPConnection(url.netloc, timeout=timeout)
    t_send = time.time()
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        text = resp.read()[:400].decode(errors="replace")
        retry = resp.getheader("Retry-After")
        conn.close()
        return {"status": resp.status, "error": text, "retry_after": retry, "t_send": t_send}
    chunks, timings, text, err = [], {}, [], None
    try:
        for raw in resp:
            if not raw.startswith(b"data: "):
                continue
            if raw.strip() == b"data: [DONE]":
                break
            d = json.loads(raw[6:])
            if d.get("error"):
                err = str(d["error"])[:400]
                break
            if d.get("timings"):
                timings = {k: d["timings"].get(k) for k in ("prompt_n", "cache_n", "predicted_n")}
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    chunks.append(time.time())
                    text.append(delta.get("content") or "")
    except Exception as e:  # noqa: BLE001 - a broken stream is a result, not a crash
        err = f"{type(e).__name__}: {e}"
    conn.close()
    return {"status": 200, "error": err, "t_send": t_send, "chunks": chunks, "timings": timings, "text": "".join(text)}


def sampling_params(args, seed_offset=0):
    return {
        "temperature": getattr(args, "temperature", 1.0),
        "top_p": getattr(args, "top_p", 1.0),
        "top_k": getattr(args, "top_k", 0),
        "min_p": getattr(args, "min_p", 0.0),
        "seed": getattr(args, "seed", 42) + seed_offset,
    }


def conversation(i, args, url, system, results, t_end, lock, gate=None):
    rng = random.Random(getattr(args, "seed", 42) * 7919 + i)
    if args.prompt_min == args.prompt_max:
        size = args.prompt_min
    else:
        size = int(round(math.exp(rng.uniform(math.log(args.prompt_min), math.log(args.prompt_max)))))
        size = max(args.prompt_min, min(args.prompt_max, size))
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Conversation {i}. Read this archive, then answer briefly. " + filler(rng, size)
                 + " Summarise the archive in three sentences."}]
    spread = rng.uniform(0, args.start_spread)
    if spread > 0:
        if time.time() + spread >= t_end:
            return
        time.sleep(spread)
    turn, total = 0, 0
    while time.time() < t_end:
        body = {"model": "default", "messages": messages, "max_tokens": args.max_tokens,
                **sampling_params(args, i * 1000 + turn), "stream": True, "timings_per_token": False}
        tries, r = 0, None
        while True:
            with (gate if gate is not None else nullcontext()):
                if time.time() >= t_end:
                    break
                r = chat(url, body, args.timeout)
            if r["status"] == 503 and tries < args.retries:
                retry_wait = float(r.get("retry_after") or 1)
                if time.time() + retry_wait >= t_end:
                    break
                tries += 1
                time.sleep(retry_wait)
                continue
            break
        if r is None:
            break
        r.update({"conv": i, "turn": turn, "tries": tries, "history": total, "first_size": size})
        with lock:
            results.append(r)
        if r["status"] != 200 or r["error"]:
            if r["status"] == 200 and r.get("chunks"):
                break  # a decoding request failed: keep it, and end this conversation
            if time.time() + 1 >= t_end:
                break
            time.sleep(1)
            continue
        t = r["timings"]
        total = (t.get("prompt_n") or 0) + (t.get("cache_n") or 0) + (t.get("predicted_n") or 0)
        messages.append({"role": "assistant", "content": r.pop("text")})
        messages.append({"role": "user", "content": filler(rng, args.grow) + " Continue: add one more sentence."})
        turn += 1
        gap = rng.uniform(args.gap_min, args.gap_max)
        if time.time() + gap >= t_end:
            break
        time.sleep(gap)


def summarise(results, events, args):
    restores = [e for e in events if e["kind"] == "restore"]
    offloads = [e for e in events if e["kind"] == "offload"]
    classes = {"cold": [], "restored": [], "resident": [], "reread": []}
    for r in results:
        if r["status"] != 200 or r["error"] or not r.get("chunks"):
            continue
        ttft = r["chunks"][0] - r["t_send"]
        t = r["timings"]
        if r["turn"] == 0:
            cls = "cold"
        elif any(r["t_send"] - 0.5 <= e["t1"] <= r["chunks"][0] + 0.5 and abs(e["tokens"] - r["history"]) <= 64
                 for e in restores):
            cls = "restored"
        elif (t.get("cache_n") or 0) >= 0.8 * r["history"]:
            cls = "resident"
        else:
            cls = "reread"
        r["class"] = cls
        classes[cls].append({"ttft": ttft, "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"), "history": r["history"]})

    spans = sorted((e["t0"], e["t1"]) for e in events)

    def overlaps(a, b):
        return any(s0 < b and s1 > a for s0, s1 in spans)

    gaps_in, gaps_out = [], []
    for r in results:
        ch = r.get("chunks") or []
        for a, b in zip(ch, ch[1:]):
            (gaps_in if overlaps(a, b) else gaps_out).append(b - a)

    def stats(xs):
        return {"n": len(xs), "p50": pct(xs, 0.5), "p90": pct(xs, 0.9), "p99": pct(xs, 0.99), "max": max(xs) if xs else None}

    def rate(es):
        return [e["bytes"] / (e["ms"] / 1000) / 1e9 for e in es if e["ms"] > 0]

    decoding_failed = [r for r in results if r["status"] == 200 and r["error"] and r.get("chunks")]
    out = {
        "args": vars(args),
        "turns": len(results),
        "ok": sum(1 for r in results if r["status"] == 200 and not r["error"]),
        "http_503": sum(1 for r in results if r["status"] == 503) + sum(r.get("tries", 0) for r in results),
        "other_errors": [{"conv": r["conv"], "turn": r["turn"], "status": r["status"], "error": r["error"]}
                         for r in results if r["error"] and r not in decoding_failed and r["status"] != 503],
        "decoding_failed": [{"conv": r["conv"], "turn": r["turn"], "error": r["error"], "chunks": len(r["chunks"])}
                            for r in decoding_failed],
        "ttft_s": {k: {"n": len(v), "p50": pct([x["ttft"] for x in v], 0.5), "p90": pct([x["ttft"] for x in v], 0.9),
                       "max": max([x["ttft"] for x in v], default=None),
                       "history_p50": pct([x["history"] for x in v], 0.5)} for k, v in classes.items()},
        "gaps_s": {"in_transfer": stats(gaps_in), "outside": stats(gaps_out),
                   "over_1s_in": sum(1 for g in gaps_in if g > 1), "over_1s_out": sum(1 for g in gaps_out if g > 1)},
        "offloads": {"n": len(offloads), "GBps_p50": pct(rate(offloads), 0.5), "ms_p50": pct([e["ms"] for e in offloads], 0.5),
                     "bytes_per_token_p50": pct([e["bytes"] / e["tokens"] for e in offloads if e["tokens"]], 0.5)},
        "restores": {"n": len(restores), "GBps_p50": pct(rate(restores), 0.5), "ms_p50": pct([e["ms"] for e in restores], 0.5),
                     "ms_max": max([e["ms"] for e in restores], default=None)},
        "events": events,
        "requests": [{k: v for k, v in r.items() if k not in ("chunks", "text")} | {"n_chunks": len(r.get("chunks") or []),
                     "ttft": (r["chunks"][0] - r["t_send"]) if r.get("chunks") else None} for r in results],
    }
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8103")
    ap.add_argument("--sessions", type=int, default=None,
                    help="max concurrent active sessions (e.g. 1, 8, 23); sets --conversations when omitted")
    ap.add_argument("--conversations", type=int, default=None,
                    help="total virtual conversations (default: --sessions if given, else 80)")
    ap.add_argument("--seconds", type=float, default=900, help="no new turn starts after this")
    ap.add_argument("--system", type=int, default=2000, help="tokens of the shared system prompt")
    ap.add_argument("--prompt-min", type=int, default=2000)
    ap.add_argument("--prompt-max", type=int, default=32000)
    ap.add_argument("--grow", type=int, default=300, help="tokens of each later user message")
    ap.add_argument("--gap-min", type=float, default=20)
    ap.add_argument("--gap-max", type=float, default=200)
    ap.add_argument("--start-spread", type=float, default=120)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--retries", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log", help="server log to read offload and restore lines from")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.sessions is not None and args.sessions < 1:
        ap.error("--sessions must be at least 1")
    if args.conversations is None:
        args.conversations = args.sessions if args.sessions is not None else 80
    if (args.conversations < 1 or args.prompt_min < 1 or args.prompt_max < args.prompt_min or
            args.system < 0 or args.grow < 0 or args.max_tokens < 1 or
            args.gap_min < 0 or args.gap_max < args.gap_min or args.start_spread < 0 or
            args.seconds <= 0 or args.timeout <= 0 or
            args.temperature < 0 or not 0.0 < args.top_p <= 1.0 or args.top_k < 0 or not 0.0 <= args.min_p <= 1.0):
        ap.error("invalid conversation, prompt length, timing, or sampling parameter")
    return args


def main():
    args = parse_args()

    url = urllib.parse.urlparse(args.url)
    sys_body = filler(random.Random(99), args.system)
    system = "You are a careful assistant working through archives." + (" " + sys_body if sys_body else "")
    tail = Tail(args.log) if args.log else None
    if tail:
        tail.start()
    results, lock = [], threading.Lock()
    gate = threading.Semaphore(args.sessions) if (args.sessions is not None and args.conversations > args.sessions) else None
    t_end = time.time() + args.seconds
    threads = [threading.Thread(target=conversation, args=(i, args, url, system, results, t_end, lock, gate), daemon=True)
               for i in range(args.conversations)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    time.sleep(1)
    if tail:
        tail.stop = True
    out = summarise(results, tail.events if tail else [], args)
    brief = {k: out[k] for k in ("turns", "ok", "http_503", "decoding_failed", "ttft_s", "gaps_s", "offloads", "restores")}
    brief["other_errors"] = out["other_errors"][:10]
    print(json.dumps(brief, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
