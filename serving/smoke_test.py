"""Smoke test for the LLM server (D2 "done when", reused for D8 demo-day checks).

Checks /health and /v1/models, that a request without the key gets 401 (when
VLLM_API_KEY is set), then sends one chat prompt and prints the answer, token
counts and latency. Standard library only, so it runs anywhere.

    python serving/smoke_test.py                       # http://localhost:8080
    python serving/smoke_test.py --url https://<cloud-run-url>
    VLLM_API_KEY=... python serving/smoke_test.py --url ...

Exits non-zero on any failure.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

PROMPT = (
    "In PostgreSQL, what is the default transaction isolation level? "
    "Answer in one sentence."
)


def request(url, api_key, body=None, timeout=300):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return resp.status, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("LLM_BASE_URL", "http://localhost:8080"))
    parser.add_argument("--model", default="qwen2.5-7b-instruct")
    parser.add_argument("--timeout", type=float, default=300,
                        help="seconds; a scale-to-zero cold start can take minutes")
    args = parser.parse_args()
    base = args.url.rstrip("/").removesuffix("/v1")
    api_key = os.environ.get("VLLM_API_KEY")

    try:
        t0 = time.perf_counter()
        status, _ = request(f"{base}/health", api_key, timeout=args.timeout)
        print(f"[ok] /health {status} ({time.perf_counter() - t0:.1f}s, includes any cold start)")

        _, raw = request(f"{base}/v1/models", api_key, timeout=args.timeout)
        models = [m["id"] for m in json.loads(raw)["data"]]
        if args.model not in models:
            print(f"[fail] model {args.model!r} not served; got {models}")
            return 1
        print(f"[ok] /v1/models serves {models}")

        if api_key:  # the key must still be enforced: no key -> 401
            try:
                request(f"{base}/v1/models", None, timeout=args.timeout)
                print("[fail] request without the API key was accepted; the endpoint is open")
                return 1
            except urllib.error.HTTPError as e:
                if e.code != 401:
                    raise
            print("[ok] request without the API key gets 401")

        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 64,
            "temperature": 0,
        }
        t0 = time.perf_counter()
        _, raw = request(f"{base}/v1/chat/completions", api_key, body, timeout=args.timeout)
        latency = time.perf_counter() - t0
        out = json.loads(raw)
        answer = out["choices"][0]["message"]["content"].strip()
        usage = out.get("usage", {})
        if not answer:
            print("[fail] empty completion")
            return 1
        print(f"[ok] chat completion in {latency:.2f}s, "
              f"prompt_tokens={usage.get('prompt_tokens')} "
              f"completion_tokens={usage.get('completion_tokens')}")
        print(f"     Q: {PROMPT}\n     A: {answer}")
        return 0
    except urllib.error.HTTPError as e:
        print(f"[fail] HTTP {e.code} from {e.url}: {e.read()[:300]!r}")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"[fail] cannot reach {base}: {e}")
    except (KeyError, IndexError, json.JSONDecodeError) as e:
        print(f"[fail] unexpected response shape: {e!r}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
