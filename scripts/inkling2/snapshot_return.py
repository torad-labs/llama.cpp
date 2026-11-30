#!/usr/bin/env python3
"""One conversation at a time on an idle server: cold prefill, idle offload, return by restore, and a cold reread.

  snapshot_return.py --url http://127.0.0.1:8103 --log server.log --offload 60 --sizes 8192 32768 131072 [--out FILE]

For each size: the first turn is read cold; the conversation then idles past --offload seconds, until the server logs
its slot_offload; the second turn comes back by restore (its cache_restore line); the same second turn is then sent
again with cache_prompt off, which reads the whole history cold. Bytes and times are the server's own log lines.
"""
import argparse
import json
import random
import time
import urllib.parse

import churn


def wait_event(tail, kind, since, timeout, tokens):
    t_end = time.time() + timeout
    while time.time() < t_end:
        for e in tail.events:
            if e["kind"] == kind and e["t1"] >= since and abs(e["tokens"] - tokens) <= 64:
                return e
        time.sleep(0.1)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8103")
    ap.add_argument("--log", required=True)
    ap.add_argument("--offload", type=float, default=60)
    ap.add_argument("--sizes", type=int, nargs="+", default=[8192, 32768, 131072])
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    url = urllib.parse.urlparse(args.url)
    tail = churn.Tail(args.log)
    tail.start()
    rows = []
    for n, size in enumerate(args.sizes):
        rng = random.Random(1000 + n)
        msgs = [{"role": "system", "content": f"Archive reader {n}."},
                {"role": "user", "content": churn.filler(rng, size) + " Summarise the archive in one sentence."}]
        body = {"model": "default", "messages": msgs, "max_tokens": 32, "temperature": 0, "stream": True}
        cold = churn.chat(url, body, 3600)
        t_idle = time.time()
        t = cold.get("timings") or {}
        total = (t.get("prompt_n") or 0) + (t.get("cache_n") or 0) + (t.get("predicted_n") or 0)
        off = wait_event(tail, "offload", t_idle - 1, args.offload + 300, total)
        msgs = msgs + [{"role": "assistant", "content": cold.get("text", "")},
                       {"role": "user", "content": "Add one more sentence."}]
        body = {"model": "default", "messages": msgs, "max_tokens": 32, "temperature": 0, "stream": True}
        t_ret = time.time()
        back = churn.chat(url, body, 3600)
        res = wait_event(tail, "restore", t_ret - 0.5, 30, total)
        reread = churn.chat(url, body | {"cache_prompt": False}, 3600)
        row = {"size": size,
               "cold_ttft_s": cold["chunks"][0] - cold["t_send"] if cold.get("chunks") else None, "cold_timings": cold.get("timings"),
               "offload": off, "restore": res,
               "restore_ttft_s": back["chunks"][0] - back["t_send"] if back.get("chunks") else None, "restore_timings": back.get("timings"),
               "reread_ttft_s": reread["chunks"][0] - reread["t_send"] if reread.get("chunks") else None,
               "reread_timings": reread.get("timings"),
               "same_reply": back.get("text") == reread.get("text")}
        for k in ("offload", "restore"):
            e = row[k]
            if e and e["ms"] > 0:
                row[k + "_GBps"] = e["bytes"] / (e["ms"] / 1000) / 1e9
                row[k + "_bytes_per_token"] = e["bytes"] / max(1, e["tokens"])
        print(json.dumps({k: v for k, v in row.items() if not isinstance(v, dict) or k.endswith("timings")}), flush=True)
        rows.append(row)
    tail.stop = True
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
