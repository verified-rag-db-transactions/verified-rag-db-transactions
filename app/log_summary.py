"""Summarize the per-query log (D5) for the report and for cost/query.

    python app/log_summary.py                    # app/logs/queries.jsonl
    python app/log_summary.py path/to/queries.jsonl --mode plain

Latency percentiles leave out queries that most likely hit a cold start; those
are counted separately.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


def pct(values, p):
    if not values:
        return None
    values = sorted(values)
    i = min(len(values) - 1, max(0, round(p / 100 * (len(values) - 1))))
    return values[i]


def fmt(x, unit=""):
    return "n/a" if x is None else f"{x:.3f}{unit}" if isinstance(x, float) else f"{x}{unit}"


def summarize(records):
    ok = [r for r in records if not r.get("error")]
    warm = [r for r in ok if not r.get("cold_start_suspected")]
    mean = lambda key, rs=ok: statistics.fmean([r[key] for r in rs]) if rs else None  # noqa: E731
    return {
        "queries": len(records),
        "errors": len(records) - len(ok),
        "cold_starts": len(ok) - len(warm),
        "total_s_p50": pct([r["total_s"] for r in warm], 50),
        "total_s_p95": pct([r["total_s"] for r in warm], 95),
        "llm_s_p50": pct([r["llm_s"] for r in warm], 50),
        "llm_s_p95": pct([r["llm_s"] for r in warm], 95),
        "retrieval_s_p50": pct([r["retrieval_s"] for r in warm], 50),
        "prompt_tokens_mean": mean("prompt_tokens"),
        "completion_tokens_mean": mean("completion_tokens"),
        "gpu_s_total": sum(r["gpu_s"] for r in ok),
        "gpu_s_mean": mean("gpu_s"),
        "cost_usd_per_query_mean": mean("est_cost_usd"),
        "cost_usd_total": sum(r["est_cost_usd"] for r in ok),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", nargs="?", default=config.QUERY_LOG, type=Path)
    ap.add_argument("--mode", help="only rows with this mode, e.g. plain or verified")
    args = ap.parse_args()
    if not args.path.exists():
        sys.exit(f"no log at {args.path}")
    records = [json.loads(line) for line in open(args.path, encoding="utf-8") if line.strip()]
    if args.mode:
        records = [r for r in records if r.get("mode") == args.mode]
    for key, value in summarize(records).items():
        print(f"{key:26} {fmt(value)}")


if __name__ == "__main__":
    main()
