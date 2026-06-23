#!/usr/bin/env python3
"""
summarize: 5-point summary agent backed by the RunPod vLLM endpoint.

Sends text to the OpenAI-compatible /v1/chat/completions API served by vLLM
(the qwen3-coder pod from this lab) and prints a clean 5-point numbered list.

Input (one of):
  python summarize.py --file notes.txt
  python summarize.py "paste the text right here"
  cat article.md | python summarize.py          # reads stdin if no file/arg

Endpoint (precedence: --base-url > RUNPOD_BASE_URL env > built-in default):
  # running ON the pod (default targets localhost):
  python summarize.py --file notes.txt
  # running OFF the pod, against the public proxy (pod id changes per migration):
  python summarize.py --file notes.txt --base-url https://<pod>-8000.proxy.runpod.net/v1
  RUNPOD_BASE_URL=https://<pod>-8000.proxy.runpod.net/v1 python summarize.py --file notes.txt

The default base URL is localhost (for running on the pod itself). To hit the
pod remotely, pass the current proxy URL via --base-url or RUNPOD_BASE_URL --
the pod id changes every time the pod is recreated/migrated. Never hardcode a
live proxy URL here: this repo is public and vLLM is unauthenticated by default.
Find the current served model name with:  curl <base-url>/models
"""

import argparse
import os
import re
import sys

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install requests")


# Default to localhost so this is safe to commit and correct for running on the
# pod. To reach the pod remotely, pass --base-url / RUNPOD_BASE_URL with the
# current proxy URL (see docstring). The model id is the SHORT served name from
# /v1/models ("qwen3-coder"), NOT the long cyankiwi/... repo path.
DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_MODEL = "qwen3-coder"

# qwen3-coder serves max_model_len 32768. Leave generous headroom for the
# prompt; we only need a short summary back.
SUMMARY_MAX_TOKENS = 600
REQUEST_TIMEOUT_S = 120

SYSTEM_PROMPT = (
    "You are a precise summarizer. Read the user's text and produce exactly "
    "five concise bullet points capturing its most important ideas. Output ONLY "
    "the five points as a numbered list (1. through 5.), one point per line, with "
    "no preamble, no heading, and no closing remarks. Each point is a single "
    "sentence."
)


def read_input(file_path, inline_text):
    """Resolve the text to summarize from --file, an inline arg, or stdin."""
    if file_path:
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError as e:
            sys.exit(f"Could not read --file {file_path!r}: {e}")
    if inline_text:
        return inline_text
    if not sys.stdin.isatty():
        return sys.stdin.read()
    sys.exit("No input. Pass --file PATH, an inline string, or pipe text via stdin.")


def summarize(text, base_url, model):
    """Call the vLLM endpoint and return the raw model text (the 5-point list).
    Raises requests exceptions on network/HTTP failure so the caller can report."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "temperature": 0.2,   # low: summaries should be stable, not creative
        "max_tokens": SUMMARY_MAX_TOKENS,
        "stream": False,
    }
    r = requests.post(base_url.rstrip("/") + "/chat/completions",
                      json=payload, timeout=REQUEST_TIMEOUT_S)
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"].strip()


def normalize_points(raw):
    """Best-effort cleanup: keep only the numbered/bulleted lines, renumber 1-5.
    The model is instructed to return a clean list, but we don't fully trust it."""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    points = []
    for ln in lines:
        # strip a leading "1.", "1)", "-", "*", "•" marker if present
        cleaned = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", ln).strip()
        if cleaned:
            points.append(cleaned)
    # If parsing collapsed everything (unexpected format), fall back to raw.
    if not points:
        return raw
    points = points[:5]
    return "\n".join(f"{i}. {p}" for i, p in enumerate(points, 1))


def main():
    ap = argparse.ArgumentParser(
        description="Summarize text into 5 points using the RunPod vLLM endpoint.")
    ap.add_argument("text", nargs="?", help="text to summarize (or use --file / stdin)")
    ap.add_argument("--file", help="path to a text file to summarize")
    ap.add_argument("--base-url",
                    default=os.environ.get("RUNPOD_BASE_URL", DEFAULT_BASE_URL),
                    help="OpenAI-compatible base URL (default: built-in / RUNPOD_BASE_URL env)")
    ap.add_argument("--model", default=os.environ.get("RUNPOD_MODEL", DEFAULT_MODEL),
                    help="served model id (default: qwen3-coder / RUNPOD_MODEL env)")
    args = ap.parse_args()

    text = read_input(args.file, args.text)
    if not text.strip():
        sys.exit("Input text is empty.")

    try:
        raw = summarize(text, args.base_url, args.model)
    except requests.exceptions.Timeout:
        sys.exit(f"Request timed out after {REQUEST_TIMEOUT_S}s against {args.base_url}.")
    except requests.exceptions.ConnectionError:
        sys.exit(f"Could not connect to {args.base_url}. Is the pod up and the URL current?")
    except requests.exceptions.HTTPError as e:
        sys.exit(f"Server returned an error: {e}. Check the model id ({args.model!r}) "
                 f"matches /v1/models on the pod.")

    print(normalize_points(raw))


if __name__ == "__main__":
    main()
