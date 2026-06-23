#!/usr/bin/env python3
"""
loadgen: closed-loop concurrency load generator for an inference endpoint.

Purpose (operations learning, NOT app benchmarking): hold the model+config
fixed (the winner from sweep.py) and vary CONCURRENCY to find the "knee" --
the point where adding one more concurrent request makes per-request tail
latency degrade faster than aggregate throughput improves. That knee is your
real capacity number for this setup.

Design decisions baked in (see the chat that produced this):
  * CLOSED-LOOP: N persistent workers, each does request -> await -> repeat.
    Real concurrency never exceeds N, so the knee is clean to read.
  * Measures BOTH sides of the tension:
      - aggregate throughput (req/s and output tok/s across all workers)
      - per-request latency: TTFT and total, reported p50/p95/p99
    A higher-throughput level with a worse p99 is NOT "better" -- the tool
    prints both so you can see the trade-off, not just one number.
  * WARMUP DISCARD: the first `warmup` completed requests at each level are
    thrown away (cold cache, allocations) so you measure steady state.
  * Streaming so TTFT is real (time to first token), not just total latency.

Hits an OpenAI-compatible /v1/chat/completions endpoint directly -- no RAG,
no app layer -- to isolate pure model serving capacity.

Usage:
  python loadgen.py --base-url http://localhost:8080/v1 --model local-model
  python loadgen.py --base-url http://localhost:8080/v1 --model local-model \
      --levels 1,2,4,8,16 --requests-per-level 40 --warmup 5 --max-tokens 128
"""

import argparse
import csv
import json
import queue
import statistics
import sys
import threading
import time
from datetime import datetime

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install requests")


# A small pool of varied prompts so we're not serving one cached completion
# over and over. Kept generic; swap for RAG-shaped prompts later if wanted.
PROMPTS = [
    "Explain what a hash map is in two sentences.",
    "Write a haiku about debugging.",
    "List three causes of memory fragmentation.",
    "Summarize the CAP theorem in plain language.",
    "What is the difference between latency and throughput?",
    "Give a one-paragraph overview of how TLS handshakes work.",
    "Name four common HTTP status codes and what they mean.",
    "Explain backpressure in streaming systems briefly.",
]


def stream_one(base_url, model, prompt, max_tokens, timeout_s):
    """One streamed request. Returns (ttft_s, total_s, n_out_tokens).
    ttft = time to first content token. Raises on error/timeout."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft = None
    n_tok = 0
    with requests.post(base_url.rstrip("/") + "/chat/completions",
                       json=payload, timeout=timeout_s, stream=True) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("data: "):
                line = line[6:]
            if line.strip() == "[DONE]":
                break
            try:
                chunk = json.loads(line)
            except ValueError:
                continue
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            piece = delta.get("content")
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n_tok += 1
    total = time.perf_counter() - t0
    if ttft is None:
        ttft = total  # produced no tokens; treat TTFT as total so it's visible
    return ttft, total, n_tok


def run_level(base_url, model, concurrency, n_requests, warmup,
              max_tokens, timeout_s):
    """Closed-loop: `concurrency` workers pull jobs from a shared queue until
    n_requests are done. First `warmup` completions are flagged and discarded.
    Returns the list of steady-state per-request records + wall-clock window."""
    jobs = queue.Queue()
    for i in range(n_requests):
        jobs.put(i)
    results = []
    results_lock = threading.Lock()
    completed = {"n": 0}
    steady_start = {"t": None}  # wall clock when warmup ends (for throughput)

    def worker():
        while True:
            try:
                idx = jobs.get_nowait()
            except queue.Empty:
                return
            prompt = PROMPTS[idx % len(PROMPTS)]
            rec = {"ok": False, "ttft": None, "total": None, "ntok": 0}
            try:
                ttft, total, ntok = stream_one(base_url, model, prompt,
                                                max_tokens, timeout_s)
                rec.update(ok=True, ttft=ttft, total=total, ntok=ntok)
            except Exception as e:
                rec["err"] = str(e)[:120]
            with results_lock:
                completed["n"] += 1
                # The moment warmup is done, start the throughput clock.
                if completed["n"] == warmup:
                    steady_start["t"] = time.perf_counter()
                rec["warmup"] = completed["n"] <= warmup
                results.append(rec)
            jobs.task_done()

    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    t_start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    t_end = time.perf_counter()

    # Throughput is measured over the STEADY window only (after warmup).
    window_start = steady_start["t"] if steady_start["t"] is not None else t_start
    window = max(t_end - window_start, 1e-9)
    return results, window


def pct(values, p):
    if not values:
        return float("nan")
    return statistics.quantiles(values, n=100)[p - 1] if len(values) > 1 else values[0]


def summarize_level(concurrency, results, window):
    steady = [r for r in results if r["ok"] and not r["warmup"]]
    errors = [r for r in results if not r["ok"]]
    n_steady = len(steady)
    if n_steady == 0:
        return {
            "concurrency": concurrency, "ok": 0, "errors": len(errors),
            "req_s": 0, "out_tps": 0,
            "ttft_p50": float("nan"), "ttft_p95": float("nan"), "ttft_p99": float("nan"),
            "tot_p50": float("nan"), "tot_p95": float("nan"), "tot_p99": float("nan"),
        }
    ttfts = sorted(r["ttft"] for r in steady)
    totals = sorted(r["total"] for r in steady)
    out_tokens = sum(r["ntok"] for r in steady)
    return {
        "concurrency": concurrency,
        "ok": n_steady,
        "errors": len(errors),
        "req_s": round(n_steady / window, 2),
        "out_tps": round(out_tokens / window, 1),
        "ttft_p50": round(pct(ttfts, 50), 3),
        "ttft_p95": round(pct(ttfts, 95), 3),
        "ttft_p99": round(pct(ttfts, 99), 3),
        "tot_p50": round(pct(totals, 50), 3),
        "tot_p95": round(pct(totals, 95), 3),
        "tot_p99": round(pct(totals, 99), 3),
    }


def detect_knee(summaries, ttft_degrade_factor=3.0):
    """Locate the capacity knee using TAIL LATENCY as the primary signal.

    Why not throughput: aggregate req/s keeps rising well past the point where
    the system is usable, because adding queued requests still adds completed
    work over time -- it just makes each individual request wait. So a
    throughput-only rule mislabels the knee (it did, in both directions, on
    real runs). The thing a user actually feels is time-to-first-token, and
    TTFT is what blows up when requests start queueing for a slot.

    Rule: the knee is the highest concurrency whose TTFT p99 is still within
    `ttft_degrade_factor` x the TTFT p99 at the lowest concurrency tested
    (the unloaded baseline). The first level that exceeds that multiple is
    where queueing dominates; the level before it is practical capacity.

    Returns (knee_concurrency, explanation)."""
    ok = [s for s in summaries if s["ok"] > 0 and s["ttft_p99"] == s["ttft_p99"]]  # drop NaN
    if len(ok) < 2:
        return None, "Not enough successful levels to locate a knee."

    baseline = ok[0]["ttft_p99"]
    threshold = baseline * ttft_degrade_factor

    for i in range(1, len(ok)):
        if ok[i]["ttft_p99"] > threshold:
            knee = ok[i - 1]["concurrency"]
            return knee, (
                f"TTFT p99 jumped to {ok[i]['ttft_p99']:.1f}s at concurrency "
                f"{ok[i]['concurrency']} -- past {ttft_degrade_factor:g}x the unloaded "
                f"baseline ({baseline:.1f}s). Requests are now queueing for a slot. "
                f"Practical capacity ~{knee} concurrent (TTFT still "
                f"{ok[i-1]['ttft_p99']:.1f}s there). Note throughput keeps rising "
                f"past this point, but that's queued work, not usable headroom.")

    # TTFT stayed flat across every level tested -> slots not yet saturated.
    top = ok[-1]
    return top["concurrency"], (
        f"TTFT p99 stayed within {ttft_degrade_factor:g}x baseline through the top "
        f"level tested ({top['concurrency']}, TTFT {top['ttft_p99']:.1f}s). Slots are "
        f"not saturated yet -- the knee is at or above {top['concurrency']}. Raise "
        f"--parallel and test higher concurrency to find the real ceiling.")


def main():
    ap = argparse.ArgumentParser(description="Closed-loop concurrency load generator for an inference endpoint.")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible base, e.g. http://localhost:8080/v1")
    ap.add_argument("--model", required=True, help="model id the server expects")
    ap.add_argument("--levels", default="1,2,4,8,16", help="comma-separated concurrency levels")
    ap.add_argument("--requests-per-level", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5, help="completions discarded per level")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=int, default=120, help="per-request timeout (s)")
    args = ap.parse_args()

    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    if args.requests_per_level <= args.warmup:
        sys.exit(f"requests-per-level ({args.requests_per_level}) must exceed warmup ({args.warmup}).")

    print(f"Endpoint: {args.base_url}  model={args.model}")
    print(f"Levels: {levels}  requests/level={args.requests_per_level}  "
          f"warmup={args.warmup}  max_tokens={args.max_tokens}\n")

    summaries = []
    for c in levels:
        print(f"--- concurrency={c} : running {args.requests_per_level} requests "
              f"({args.warmup} warmup discarded) ...")
        results, window = run_level(args.base_url, args.model, c,
                                    args.requests_per_level, args.warmup,
                                    args.max_tokens, args.timeout)
        s = summarize_level(c, results, window)
        summaries.append(s)
        if s["ok"] == 0:
            print(f"    ALL FAILED ({s['errors']} errors). Sample: "
                  f"{next((r.get('err') for r in results if not r['ok']), '')}\n")
        else:
            print(f"    req/s={s['req_s']}  out_tok/s={s['out_tps']}  "
                  f"TTFT p50/p95/p99={s['ttft_p50']}/{s['ttft_p95']}/{s['ttft_p99']}s  "
                  f"total p99={s['tot_p99']}s  errors={s['errors']}\n")

    # CSV
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = f"loadgen_{ts}.csv"
    cols = ["concurrency", "ok", "errors", "req_s", "out_tps",
            "ttft_p50", "ttft_p95", "ttft_p99", "tot_p50", "tot_p95", "tot_p99"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(summaries)

    # Report table
    print("=" * 92)
    print(f"RESULTS  (CSV: {out})")
    print("=" * 92)
    hdr = (f"{'conc':>4} {'req/s':>7} {'tok/s':>7} "
           f"{'TTFTp50':>8} {'TTFTp95':>8} {'TTFTp99':>8} "
           f"{'totp95':>7} {'totp99':>7} {'err':>4}")
    print(hdr); print("-" * len(hdr))
    for s in summaries:
        print(f"{s['concurrency']:>4} {s['req_s']:>7} {s['out_tps']:>7} "
              f"{s['ttft_p50']:>8} {s['ttft_p95']:>8} {s['ttft_p99']:>8} "
              f"{s['tot_p95']:>7} {s['tot_p99']:>7} {s['errors']:>4}")
    print("-" * len(hdr))

    knee, why = detect_knee(summaries)
    print(f"\nKNEE: {why}")
    print("\nHow to read this: throughput (req/s, tok/s) rising while TTFT p99 stays")
    print("flat = healthy headroom. When p99 starts climbing fast but req/s barely")
    print("moves, you're past the knee -- extra load only adds queueing delay, not")
    print("useful work. On shared-memory Arc expect the knee at low concurrency.")


if __name__ == "__main__":
    main()
