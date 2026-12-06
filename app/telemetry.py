"""Per-query log of tokens, latency and GPU-seconds (task D5).

Each query appends one JSON line to config.QUERY_LOG. `log_summary.py` turns the
file into the numbers for the report (Sec 3 Serving) and for cost/query (C5).

GPU-seconds: the server has one L4 per instance, so the wall-clock time of the LLM
request is the time it held the GPU. With several requests in flight at once this
over-counts, so treat it as an upper bound. Cost per query is GPU-seconds times the
instance price; it leaves out idle time before scale-to-zero.

Cold starts: an LLM call counts as a suspected cold start when the time it took beyond what
decoding its output explains (completion tokens at COLD_START_MIN_DECODE_TOK_S) is more than
COLD_START_THRESHOLD_S. A long answer alone is not a cold start; a request that waited minutes
for the GPU to start is.

With QUERY_LOG_STDOUT=1 (set in the Docker image) each record is also printed as one JSON line,
so on Cloud Run it lands in Cloud Logging and outlives the container's disk.
"""
import json
import os
import time
import uuid
from datetime import datetime, timezone

import config


def cold_start_suspected(llm_s, completion_tokens):
    if llm_s is None:
        return False
    decode_s = (completion_tokens or 0) / config.COLD_START_MIN_DECODE_TOK_S
    return llm_s - decode_s > config.COLD_START_THRESHOLD_S


def make_record(question, result=None, *, system=None, version=None, k=None, mode="plain", total_s=None,
                error=None):
    usage = (result or {}).get("usage", {})
    timings = (result or {}).get("timings", {})
    llm_s = timings.get("llm_s")
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query_id": uuid.uuid4().hex[:12],
        "mode": mode,
        "model": config.LLM_MODEL,
        "question": question,
        "system_filter": system,
        "version_filter": version,
        "k": k,
        "n_sources": len((result or {}).get("sources", [])),
        "n_cited": len((result or {}).get("citations", [])),
        "cited_chunk_ids": [c["chunk_id"] for c in (result or {}).get("citations", [])],
        "invalid_citations": (result or {}).get("invalid_citations", []),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": (usage["prompt_tokens"] + usage["completion_tokens"]) if usage else None,
        "retrieval_s": round(timings["retrieval_s"], 4) if "retrieval_s" in timings else None,
        "llm_s": round(llm_s, 3) if llm_s is not None else None,
        "total_s": round(total_s, 3) if total_s is not None else None,
        "gpu_s": round(llm_s, 3) if llm_s is not None else None,
        "est_cost_usd": round(llm_s * config.INSTANCE_USD_PER_HOUR / 3600, 6) if llm_s is not None else None,
        "cold_start_suspected": cold_start_suspected(llm_s, usage.get("completion_tokens")),
        "verification_status": ((result or {}).get("verification") or {}).get("status"),
        "retries": ((result or {}).get("verification") or {}).get("retries"),
        "llm_calls": sum(1 for s in ((result or {}).get("timings") or {}).get("steps", []) if s.get("step") != "retrieve")
                     or (1 if llm_s is not None else 0),
        "error": error,
    }


def write(record, path=None):
    path = path or config.QUERY_LOG
    line = json.dumps(record, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    if os.environ.get("QUERY_LOG_STDOUT") == "1":
        print("query_log " + line, flush=True)


def logged_answer(answer_fn, question, *, system=None, version=None, k=6, mode="plain", path=None, **kw):
    """Run answer_fn(question, system=..., k=..., **kw), log the query, and return the result.

    version is passed on only when set, so an answer_fn without a version argument still works.
    Failed queries are logged with their error and the exception is re-raised.
    """
    if version is not None:
        kw["version"] = version
    t0 = time.perf_counter()
    try:
        result = answer_fn(question, system=system, k=k, **kw)
    except Exception as e:
        write(make_record(question, system=system, version=version, k=k, mode=mode,
                          total_s=time.perf_counter() - t0, error=f"{type(e).__name__}: {e}"), path)
        raise
    record = make_record(question, result, system=system, version=version, k=k, mode=mode,
                         total_s=time.perf_counter() - t0)
    write(record, path)
    result["log"] = record
    return result
