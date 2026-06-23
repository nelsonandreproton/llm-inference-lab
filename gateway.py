#!/usr/bin/env python3
"""
gateway: an admission-control reverse proxy in front of an inference server.

Why this exists (operations learning): a bare llama-server queues unbounded --
throw 32 requests at 8 slots and everyone degrades to a 57s TTFT, nobody is
told "no". That protects no one. This gateway turns the capacity number you
MEASURED with loadgen (the knee, ~8) into a POLICY:

  zone 1  in-flight <= max_inflight        -> pass straight through
  zone 2  max_inflight < in-flight, queue not full -> wait in a bounded queue
  zone 3  queue full                        -> reject with 429 + Retry-After

The point is the difference between "degrade everybody" and "serve the ones you
admitted well, and tell the rest to come back". The ceiling protects the
latency of already-admitted requests instead of spreading pain across all.

It is an OpenAI-compatible passthrough: same /v1/* paths, streaming preserved
token-by-token (so TTFT stays real and pi / loadgen work unchanged). Adds a
/gateway/metrics endpoint for live in-flight / queue / admission stats.

Run:
  python gateway.py --upstream http://localhost:8080 --port 9000 \
      --max-inflight 8 --max-queue 16

Then point loadgen (or pi) at the gateway instead of the server:
  python loadgen.py --base-url http://localhost:9000/v1 --model local-model

Set --max-queue to a huge number to emulate "queue everything" (no protection)
and compare against a small ceiling -- that A/B is the whole lesson.
"""

import argparse
import asyncio
import time

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse


class Limiter:
    """Admission control. A semaphore caps concurrent upstream requests at
    max_inflight; a separate counter caps how many may WAIT for that semaphore
    (the queue). Past both, we reject. The waiting-counter is what makes the
    queue bounded -- without it, asyncio would happily park unlimited waiters."""

    def __init__(self, max_inflight, max_queue):
        self.max_inflight = max_inflight
        self.max_queue = max_queue
        self._sem = asyncio.Semaphore(max_inflight)
        self._inflight = 0
        self._queued = 0
        self._lock = asyncio.Lock()
        # cumulative stats
        self.admitted = 0
        self.rejected = 0
        self.peak_inflight = 0
        self.peak_queued = 0

    async def try_acquire(self):
        """Returns True if admitted (caller MUST call release later), or False
        if rejected because the queue is full. May await while queued."""
        async with self._lock:
            if self._queued >= self.max_queue and self._sem.locked():
                # No room to even wait. Reject.
                self.rejected += 1
                return False
            self._queued += 1
            self.peak_queued = max(self.peak_queued, self._queued)

        # Wait for an in-flight slot. This is the bounded queue.
        await self._sem.acquire()

        async with self._lock:
            self._queued -= 1
            self._inflight += 1
            self.admitted += 1
            self.peak_inflight = max(self.peak_inflight, self._inflight)
        return True

    async def release(self):
        async with self._lock:
            self._inflight -= 1
        self._sem.release()

    def snapshot(self):
        return {
            "in_flight": self._inflight,
            "queued": self._queued,
            "max_inflight": self.max_inflight,
            "max_queue": self.max_queue,
            "admitted_total": self.admitted,
            "rejected_total": self.rejected,
            "peak_inflight": self.peak_inflight,
            "peak_queued": self.peak_queued,
        }


def build_app(upstream, limiter, retry_after):
    app = FastAPI()
    # One shared client; generous timeout because upstream decode is slow.
    client = httpx.AsyncClient(base_url=upstream, timeout=httpx.Timeout(600.0))

    @app.get("/gateway/metrics")
    async def metrics():
        return JSONResponse(limiter.snapshot())

    @app.api_route("/{path:path}", methods=["GET", "POST"])
    async def proxy(path: str, request: Request):
        # Health/metrics-style GETs bypass admission control entirely.
        if request.method == "GET" and not path.startswith("v1/"):
            r = await client.get("/" + path)
            return Response(content=r.content, status_code=r.status_code,
                            headers={"content-type": r.headers.get("content-type", "application/json")})

        admitted = await limiter.try_acquire()
        if not admitted:
            # Zone 3: queue full. Reject with a Retry-After hint.
            return JSONResponse(
                status_code=429,
                content={"error": {"message": "gateway at capacity; queue full",
                                    "type": "rate_limit", "code": 429}},
                headers={"Retry-After": str(retry_after)},
            )

        body = await request.body()
        # Detect streaming so we can proxy SSE chunk-by-chunk (preserve TTFT).
        is_stream = b'"stream":true' in body.replace(b" ", b"") or b'"stream": true' in body

        fwd_headers = {k: v for k, v in request.headers.items()
                       if k.lower() not in ("host", "content-length")}

        if is_stream:
            async def event_stream():
                try:
                    async with client.stream("POST", "/" + path, content=body,
                                             headers=fwd_headers) as upstream_resp:
                        async for chunk in upstream_resp.aiter_raw():
                            yield chunk
                finally:
                    await limiter.release()
            return StreamingResponse(event_stream(), media_type="text/event-stream")
        else:
            try:
                r = await client.post("/" + path, content=body, headers=fwd_headers)
                return Response(content=r.content, status_code=r.status_code,
                                headers={"content-type": r.headers.get("content-type", "application/json")})
            finally:
                await limiter.release()

    @app.on_event("shutdown")
    async def _close():
        await client.aclose()

    return app


def main():
    ap = argparse.ArgumentParser(description="Admission-control gateway for an inference server.")
    ap.add_argument("--upstream", default="http://localhost:8080", help="inference server base URL")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--max-inflight", type=int, default=8,
                    help="concurrent requests passed to upstream (set to your measured knee)")
    ap.add_argument("--max-queue", type=int, default=16,
                    help="how many may WAIT beyond max-inflight before 429 (huge = emulate no protection)")
    ap.add_argument("--retry-after", type=int, default=5, help="Retry-After seconds sent on 429")
    args = ap.parse_args()

    limiter = Limiter(args.max_inflight, args.max_queue)
    app = build_app(args.upstream.rstrip("/"), limiter, args.retry_after)
    print(f"Gateway -> {args.upstream}  on :{args.port}  "
          f"max_inflight={args.max_inflight} max_queue={args.max_queue}")
    print(f"Metrics: http://localhost:{args.port}/gateway/metrics")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
