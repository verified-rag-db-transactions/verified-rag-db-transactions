"""Run plain and verified mode on the B2 sample questions and print a comparison.

    export VLLM_API_KEY=...   # never commit it
    python b_eval/run_sample.py [--only s01,s02] [--out b_eval/results/sample.jsonl]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import config  # noqa: E402
import pipeline  # noqa: E402
import verifier  # noqa: E402
from llm import LLM  # noqa: E402
from retrieval import BM25Retriever  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(ROOT / "b_eval" / "results" / "sample.jsonl"))
    ap.add_argument("--budget", type=float, default=90.0)
    args = ap.parse_args()

    qs = json.loads((ROOT / "b_eval" / "sample_questions.json").read_text())
    if args.only:
        qs = [q for q in qs if q["id"] in args.only.split(",")]
    retriever = BM25Retriever.from_file(config.CHUNKS_PATH)
    llm = LLM()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for q in qs:
            for mode, fn in (("plain", pipeline.answer),
                             ("verified", lambda *a, **k: verifier.verified_answer(*a, budget_s=args.budget, **k))):
                t0 = time.perf_counter()
                r = fn(q["question"], retriever, llm)
                wall = time.perf_counter() - t0
                v = r.get("verification", {})
                rec = {"id": q["id"], "mode": mode, "question": q["question"], "expect": q["expect"],
                       "answer": r["answer"], "cited": [c["chunk_id"] for c in r["citations"]],
                       "usage": r["usage"], "wall_s": wall, "steps": r["timings"].get("steps"),
                       "status": v.get("status"), "retries": v.get("retries"), "issues": [a["issues"] for a in v.get("attempts", [])]}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"{q['id']} {mode:8s} {wall:6.1f}s tokens={sum(r['usage'].values()):5d} "
                      f"status={rec['status']} retries={rec['retries']}")


if __name__ == "__main__":
    main()
