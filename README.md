# llm-inference-lab

A hands-on **local LLM inference operations lab** for an Intel Arc Windows machine.
Three standalone Python scripts answer three operational questions about serving a
GGUF model locally, in order:

| Stage | Script | Question it answers |
|-------|--------|---------------------|
| 1 | [`sweep.py`](sweep.py) | *What config actually works here?* |
| 2 | [`loadgen.py`](loadgen.py) | *How much concurrency can the winning config take?* |
| 3 | [`gateway.py`](gateway.py) | *How do I enforce that capacity as policy?* |

The scripts are independent and run by hand. They are tied together only by the
OpenAI-compatible `/v1/chat/completions` API and by feeding one stage's finding
(best config → capacity knee → max in-flight) into the next stage's input.

## Why each stage exists

### 1. `sweep.py` — find the config that works
Sweeps **GPU-offload fraction × context size** against a fixed engine to find which
combos work and which silently fall off the Intel Arc "slowness cliff" (the
"6 minutes for 1+1" pathology). For each combo it relaunches the server, probes
which backend was actually selected (Vulkan / CPU / SYCL, so a silent CPU fallback
is visible), then fires a trivial **canary prompt with a hard timeout**. A config
that takes longer than the timeout on "1+1" is marked `FAIL_TIMEOUT` rather than
hanging the whole sweep — **the hard timeout is the feature, not a safety net.**
Writes `sweep_<engine>_<timestamp>.csv` with the best config on top.

### 2. `loadgen.py` — find the capacity knee
A **closed-loop** load generator (N persistent workers; real concurrency never
exceeds N) that varies concurrency to find the **knee** — where adding a request
degrades tail latency faster than it adds throughput. The knee is read from
**TTFT p99**, not throughput, because aggregate throughput keeps rising past the
usable point (it's just counting queued work). Streams responses so TTFT is the
true time-to-first-token, and discards warmup completions so only steady state is
measured. Writes `loadgen_<timestamp>.csv`.

### 3. `gateway.py` — enforce the knee as policy
An admission-control reverse proxy that turns the measured knee into pass / queue /
reject zones in front of the inference server:

```
in-flight ≤ max-inflight              → pass straight through
max-inflight < in-flight, queue free  → wait in a bounded queue
queue full                            → reject with 429 + Retry-After
```

It's an OpenAI-compatible passthrough that **preserves streaming token-by-token**
(so TTFT stays real through the proxy) and exposes `/gateway/metrics` for live
in-flight / queue / admission stats.

## Requirements

```bash
pip install -r requirements.txt
```

- `sweep.py`, `loadgen.py` → `requests`
- `gateway.py` → `fastapi`, `httpx`, `uvicorn`

Tested on Python 3.11. You also need a llama.cpp `llama-server.exe` build and a
GGUF model (neither is included in this repo).

## End-to-end workflow

Run from the repo directory:

```powershell
# 1. Find the working config (relaunches the server per combo, writes sweep_*.csv)
python sweep.py --engine llamacpp `
    --model "C:\path\to\Qwen2.5-7B-Instruct-Q4_K_M.gguf" `
    --llama-bin "C:\path\to\llama.cpp\llama-server.exe"

# 2. Start the server at the winning config by hand
.\llama.cpp\llama-server.exe -m "C:\path\to\Qwen2.5-7B-Instruct-Q4_K_M.gguf" `
    --port 8080 -ngl 99 --ctx-size 8192 --parallel 8

# 3. Find the capacity knee (writes loadgen_*.csv)
python loadgen.py --base-url http://localhost:8080/v1 --model local-model

# 4. (Optional) enforce the knee as admission policy, then point loadgen at the gateway
python gateway.py --upstream http://localhost:8080 --port 9000 --max-inflight 8 --max-queue 16
python loadgen.py --base-url http://localhost:9000/v1 --model local-model
```

`sweep.py` also supports `--engine lmstudio` (drives `lms load --gpu/--context-length`);
the model argument is then an `lms ls` model key instead of a `.gguf` path.

## Notes

- **Tune `-ngl` to the model, not blindly to 99.** `sweep.py` uses `ngl=999`
  for "all layers" (llama.cpp clamps it), but `-ngl 99` when launching by hand
  assumes the model has ≤ 99 layers.
- Set `gateway.py`'s `--max-queue` to a huge number to emulate "queue everything"
  (no protection) and A/B it against a small ceiling — that comparison is the
  whole lesson of stage 3.
