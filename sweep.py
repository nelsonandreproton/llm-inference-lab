#!/usr/bin/env python3
"""
inference-sweep: find the config that actually works on this machine.

This is NOT the fairness benchmark (that's bench.py, which compares engines at
a FIXED good config). This tool does the opposite: it holds the engine fixed
and SWEEPS the config knobs that cause the pathological-slowness problem on
Intel Arc -- GPU offload fraction and context size -- to find which combos work
and which ones silently fall off a cliff (the "6 minutes for 1+1" failure).

For each config combination it:
  1. (Re)launches the engine with that config.
  2. Waits for the server to be ready.
  3. Probes the backend the server actually selected (Vulkan/CPU/SYCL) so a
     silent CPU fallback is visible in the results.
  4. Fires a tiny canary prompt ("1+1") with a HARD TIMEOUT. The timeout is the
     whole point: a config that takes 6 minutes is marked FAIL(timeout) instead
     of hanging the sweep.
  5. If the canary passes, fires a slightly longer decode prompt to measure
     real decode tok/s.
  6. Records ttft, decode tok/s, backend, load time, and pass/fail.

Engines supported:
  * llamacpp : relaunches `llama-server` per combo with -ngl / --ctx-size
  * lmstudio : uses `lms load --gpu <frac> --context-length <n>` per combo
               (REST echo_load_config confirms what actually got applied)

Usage (Windows examples):
  python sweep.py --engine llamacpp ^
      --model "C:\\models\\Qwen2.5-7B-Instruct-Q4_K_M.gguf" ^
      --llama-bin "C:\\llama\\llama-server.exe"

  python sweep.py --engine lmstudio --model qwen2.5-7b-instruct

Output: sweep_<engine>_<timestamp>.csv  + a printed table, best config on top.
"""

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install requests")


# ---------------------------------------------------------------------------
# Config grid. These are the knobs that cause the Arc slowness cliff.
# gpu: fraction of layers on GPU. 0.0 = pure CPU (the sanity baseline),
#      1.0 = everything on GPU. Intermediate values catch partial-offload
#      thrashing. ctx: context window; big ctx blows up KV cache -> swap.
# Edit these lists to widen/narrow the search.
# ---------------------------------------------------------------------------
GPU_GRID = [0.0, 0.5, 1.0]
CTX_GRID = [2048, 4096, 8192, 16384, 32768]

# Canary: must be trivial. If THIS is slow, the config is broken, full stop.
CANARY_PROMPT = "What is 1+1? Reply with just the number."
CANARY_TIMEOUT_S = 45          # anything slower than this on "1+1" is a FAIL
CANARY_EXPECT = "2"

# Decode probe: only run if canary passed. Longer output to get a real tok/s.
DECODE_PROMPT = "Count from 1 to 30, separated by spaces. Numbers only."
DECODE_TIMEOUT_S = 90
DECODE_MAX_TOKENS = 160

LLAMA_PORT = 8080
LMSTUDIO_PORT = 1234

SERVER_READY_TIMEOUT_S = 240   # large ctx (32k) KV-cache allocation is slow; don't false-flag as NO_SERVER


# ---------------------------------------------------------------------------
# Engine adapters: each knows how to (re)launch with a given config, expose an
# OpenAI-compatible base_url, report the backend, and shut down cleanly.
# ---------------------------------------------------------------------------
class LlamaCppEngine:
    name = "llamacpp"

    def __init__(self, model_path, llama_bin):
        self.model_path = model_path
        self.llama_bin = llama_bin
        self.proc = None
        self.base_url = f"http://localhost:{LLAMA_PORT}/v1"
        self._last_log = ""

    def launch(self, gpu_frac, ctx):
        # llama.cpp wants an integer layer count for -ngl. We don't know the
        # model's layer total up front, so use a large number for "all" and 0
        # for none; a mid fraction maps to a big-but-not-max number. For the
        # Arc cliff what matters is all/none/partial, so this is sufficient.
        if gpu_frac <= 0.0:
            ngl = 0
        elif gpu_frac >= 1.0:
            ngl = 999
        else:
            ngl = max(1, int(round(99 * gpu_frac)))  # partial offload

        cmd = [
            self.llama_bin,
            "-m", self.model_path,
            "--port", str(LLAMA_PORT),
            "-ngl", str(ngl),
            "--ctx-size", str(ctx),
            "--no-warmup",
        ]
        # Capture stdout+stderr to a temp log so we can probe the backend line.
        self._logf = open(f"_llama_log_{gpu_frac}_{ctx}.txt", "w+", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            cmd, stdout=self._logf, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )

    def backend(self):
        # Read the launch log; llama.cpp prints the chosen backend at startup.
        try:
            self._logf.flush()
            self._logf.seek(0)
            txt = self._logf.read()
        except Exception:
            txt = ""
        if re.search(r"Vulkan", txt, re.I):
            return "Vulkan"
        if re.search(r"\bSYCL\b", txt, re.I):
            return "SYCL"
        if re.search(r"\bCUDA\b", txt, re.I):
            return "CUDA"
        if re.search(r"using CPU backend|no usable GPU|CPU only", txt, re.I):
            return "CPU"
        return "unknown"

    def shutdown(self):
        if self.proc:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=15)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        try:
            self._logf.close()
        except Exception:
            pass


class LMStudioEngine:
    name = "lmstudio"

    def __init__(self, model_key):
        self.model_key = model_key
        self.base_url = f"http://localhost:{LMSTUDIO_PORT}/v1"
        self._applied = {}

    def launch(self, gpu_frac, ctx):
        # Ensure the server is up (idempotent), then load with the target config.
        subprocess.run(["lms", "server", "start"], capture_output=True, text=True)
        subprocess.run(["lms", "unload", "--all"], capture_output=True, text=True)
        gpu_arg = "off" if gpu_frac <= 0.0 else ("max" if gpu_frac >= 1.0 else str(gpu_frac))
        load = subprocess.run(
            ["lms", "load", self.model_key, "--gpu", gpu_arg,
             "--context-length", str(ctx), "--identifier", "sweep-model", "--yes"],
            capture_output=True, text=True,
        )
        self._applied = {"gpu": gpu_arg, "ctx": ctx, "load_out": load.stdout + load.stderr}

    def backend(self):
        # Confirm applied config via REST echo_load_config when available.
        try:
            r = requests.get(f"http://localhost:{LMSTUDIO_PORT}/api/v1/models", timeout=10)
            if r.ok and "vulkan" in r.text.lower():
                return "Vulkan"
        except Exception:
            pass
        # Fall back to parsing the load output for an engine hint.
        out = self._applied.get("load_out", "").lower()
        if "vulkan" in out:
            return "Vulkan"
        if "sycl" in out:
            return "SYCL"
        if self._applied.get("gpu") == "off":
            return "CPU"
        return "unknown"

    def shutdown(self):
        subprocess.run(["lms", "unload", "--all"], capture_output=True, text=True)


# ---------------------------------------------------------------------------
# Server readiness + a single timed chat call.
# ---------------------------------------------------------------------------
def wait_ready(base_url, timeout_s):
    deadline = time.time() + timeout_s
    url = base_url.rstrip("/") + "/models"
    while time.time() < deadline:
        try:
            if requests.get(url, timeout=5).ok:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def timed_chat(base_url, model, prompt, timeout_s, max_tokens):
    """One non-streamed call with a hard timeout. Returns (text, elapsed, ntok)
    or raises on timeout/error. The hard timeout is what catches the 6-min hang."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": False,
    }
    t0 = time.time()
    r = requests.post(base_url.rstrip("/") + "/chat/completions",
                      json=payload, timeout=timeout_s)
    elapsed = time.time() - t0
    r.raise_for_status()
    data = r.json()
    text = data["choices"][0]["message"]["content"]
    ntok = data.get("usage", {}).get("completion_tokens") or len(text.split())
    return text, elapsed, ntok


# ---------------------------------------------------------------------------
# Sweep driver.
# ---------------------------------------------------------------------------
def run_sweep(engine, model_id):
    rows = []
    combos = [(g, c) for g in GPU_GRID for c in CTX_GRID]
    print(f"Sweeping {len(combos)} config combos on engine '{engine.name}'.\n")

    for gpu_frac, ctx in combos:
        label = f"gpu={gpu_frac} ctx={ctx}"
        print(f"--- {label} : launching ...")
        row = {"engine": engine.name, "gpu": gpu_frac, "ctx": ctx,
               "backend": "", "load_s": "", "canary_s": "", "canary_ok": "",
               "decode_tps": "", "status": "", "note": ""}
        t_launch = time.time()
        try:
            engine.launch(gpu_frac, ctx)
        except Exception as e:
            row["status"] = "LAUNCH_ERROR"
            row["note"] = str(e)[:200]
            rows.append(row); print(f"    LAUNCH_ERROR: {e}\n"); continue

        if not wait_ready(engine.base_url, SERVER_READY_TIMEOUT_S):
            row["status"] = "NO_SERVER"
            row["note"] = "server did not become ready"
            engine.shutdown(); rows.append(row); print("    NO_SERVER\n"); continue

        row["load_s"] = round(time.time() - t_launch, 1)
        row["backend"] = engine.backend()
        print(f"    backend={row['backend']} load={row['load_s']}s ; canary ...")

        # --- Canary: the 6-minute detector ---
        try:
            text, elapsed, _ = timed_chat(engine.base_url, model_id,
                                           CANARY_PROMPT, CANARY_TIMEOUT_S,
                                           max_tokens=16)
            row["canary_s"] = round(elapsed, 2)
            row["canary_ok"] = CANARY_EXPECT in text
            if not row["canary_ok"]:
                row["status"] = "WRONG_ANSWER"
                row["note"] = repr(text[:80])
                engine.shutdown(); rows.append(row)
                print(f"    canary WRONG ({elapsed:.1f}s): {text[:40]!r}\n"); continue
        except requests.exceptions.Timeout:
            row["canary_s"] = f">{CANARY_TIMEOUT_S}"
            row["canary_ok"] = False
            row["status"] = "FAIL_TIMEOUT"
            row["note"] = f"canary exceeded {CANARY_TIMEOUT_S}s -- pathological config"
            engine.shutdown(); rows.append(row)
            print(f"    *** FAIL_TIMEOUT: '1+1' took >{CANARY_TIMEOUT_S}s -- this is the broken config ***\n")
            continue
        except Exception as e:
            row["status"] = "ERROR"; row["note"] = str(e)[:200]
            engine.shutdown(); rows.append(row); print(f"    ERROR: {e}\n"); continue

        # --- Decode probe: real tok/s on a config that at least works ---
        try:
            text, elapsed, ntok = timed_chat(engine.base_url, model_id,
                                              DECODE_PROMPT, DECODE_TIMEOUT_S,
                                              max_tokens=DECODE_MAX_TOKENS)
            tps = ntok / elapsed if elapsed > 0 else 0
            row["decode_tps"] = round(tps, 1)
            row["status"] = "OK"
            print(f"    OK : canary {row['canary_s']}s, decode {tps:.1f} tok/s\n")
        except requests.exceptions.Timeout:
            row["status"] = "SLOW_DECODE"
            row["note"] = f"decode exceeded {DECODE_TIMEOUT_S}s"
            print(f"    SLOW_DECODE: canary ok but decode >{DECODE_TIMEOUT_S}s\n")
        except Exception as e:
            row["status"] = "DECODE_ERROR"; row["note"] = str(e)[:200]
            print(f"    DECODE_ERROR: {e}\n")

        engine.shutdown()
        rows.append(row)
        time.sleep(3)  # let the OS reclaim VRAM/RAM before next combo

    return rows


def report(rows, engine_name):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = f"sweep_{engine_name}_{ts}.csv"
    cols = ["engine", "gpu", "ctx", "backend", "load_s", "canary_s",
            "canary_ok", "decode_tps", "status", "note"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

    # Rank: OK configs by decode tok/s desc; everything else after.
    def sort_key(r):
        ok = r["status"] == "OK"
        tps = r["decode_tps"] if isinstance(r["decode_tps"], (int, float)) else -1
        return (0 if ok else 1, -tps)
    ranked = sorted(rows, key=sort_key)

    print("\n" + "=" * 78)
    print(f"RESULTS (best first) -- full CSV: {out}")
    print("=" * 78)
    hdr = f"{'gpu':>4} {'ctx':>6} {'backend':>8} {'canary':>8} {'tok/s':>7} {'status':>14}"
    print(hdr); print("-" * len(hdr))
    for r in ranked:
        print(f"{str(r['gpu']):>4} {str(r['ctx']):>6} {str(r['backend']):>8} "
              f"{str(r['canary_s']):>8} {str(r['decode_tps']):>7} {str(r['status']):>14}")

    best = next((r for r in ranked if r["status"] == "OK"), None)
    print("-" * len(hdr))
    if best:
        print(f"\nBEST WORKING CONFIG: gpu={best['gpu']} ctx={best['ctx']} "
              f"backend={best['backend']} -> {best['decode_tps']} tok/s, "
              f"canary {best['canary_s']}s")
    else:
        print("\nNO CONFIG PASSED. Every combo was slow, wrong, or failed to start.")
        print("If even gpu=0.0 (pure CPU) failed the canary, the problem is the")
        print("model file or the engine install, NOT the Arc GPU.")
    # Targeted diagnosis of the pathology.
    timeouts = [r for r in rows if r["status"] == "FAIL_TIMEOUT"]
    if timeouts:
        gpu_only = all(r["gpu"] > 0 for r in timeouts)
        print(f"\n{len(timeouts)} config(s) hit the >45s canary pathology.")
        if gpu_only:
            print("All of them used GPU offload (gpu>0). This is the classic Arc")
            print("SYCL/partial-offload cliff: GPU path is slower than CPU. Prefer")
            print("the Vulkan backend, or run CPU-only if Vulkan isn't selected.")
    return out


def main():
    ap = argparse.ArgumentParser(description="Sweep inference configs to find what works on this machine.")
    ap.add_argument("--engine", required=True, choices=["llamacpp", "lmstudio"])
    ap.add_argument("--model", required=True,
                    help="llamacpp: path to .gguf | lmstudio: model key from `lms ls`")
    ap.add_argument("--llama-bin", default="llama-server",
                    help="path to llama-server(.exe), llamacpp only")
    ap.add_argument("--model-id", default=None,
                    help="model id sent in the API request (defaults sensibly per engine)")
    args = ap.parse_args()

    if args.engine == "llamacpp":
        engine = LlamaCppEngine(args.model, args.llama_bin)
        model_id = args.model_id or "local-model"
    else:
        engine = LMStudioEngine(args.model)
        model_id = args.model_id or "sweep-model"

    try:
        rows = run_sweep(engine, model_id)
    finally:
        engine.shutdown()
    report(rows, engine.name)


if __name__ == "__main__":
    main()
