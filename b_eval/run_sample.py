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
import eval_format  # noqa: E402
import pipeline  # noqa: E402
import verifier  # noqa: E402
from llm import LLM  # noqa: E402
from retrieval import BM25Retriever  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "b_eval" / "sample_questions.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(ROOT / "b_eval" / "results" / "sample.jsonl"))
    ap.add_argument("--eval-out", default=str(ROOT / "b_eval" / "results" / "sample_eval.jsonl"),
                    help="same runs in the C4 eval-harness format (answer_format.md)")
    ap.add_argument("--no-quotes", action="store_true", help="skip the LLM quote step; excerpts are best-matching sentences")
    ap.add_argument("--budget", type=float, default=90.0)
    args = ap.parse_args()

    qs = json.loads(Path(args.questions).read_text())
    if args.only:
        qs = [q for q in qs if q["id"] in args.only.split(",")]
    retriever = BM25Retriever.from_file(config.CHUNKS_PATH)
    llm = LLM()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    eval_out = Path(args.eval_out)
    with out.open("w") as f, eval_out.open("w") as ef:
        for q in qs:
            for mode, fn in (("plain", pipeline.answer),
                             ("verified", lambda *a, **k: verifier.verified_answer(*a, budget_s=args.budget, **k))):
                t0 = time.perf_counter()
                eval_mode = "verify" if mode == "verified" else "plain"
                try:
                    r = fn(q["question"], retriever, llm)
                except Exception as e:  # one failed question must not stop a batch run
                    ef.write(json.dumps(eval_format.failed_record(q["id"], q["question"], eval_mode, e)) + "\n")
                    print(f"{q['id']} {mode:8s} FAILED {type(e).__name__}: {e}")
                    continue
                wall = time.perf_counter() - t0
                ef.write(json.dumps(eval_format.to_eval_record(q["id"], q["question"], eval_mode, r, latency_s=wall,
                                                                             llm=None if args.no_quotes else llm)) + "\n")
                ef.flush()
                v = r.get("verification", {})
                rec = {"id": q["id"], "mode": mode, "question": q["question"], "expect": q["expect"], "expect_conflict": q.get("expect_conflict"),
                       "answer": r["answer"], "cited": [c["chunk_id"] for c in r["citations"]],
                       "usage": r["usage"], "wall_s": wall, "steps": r["timings"].get("steps"),
                       "status": v.get("status"), "retries": v.get("retries"), "conflicts": r.get("conflicts"), "issues": [a["issues"] for a in v.get("attempts", [])]}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"{q['id']} {mode:8s} {wall:6.1f}s tokens={sum(r['usage'].values()):5d} "
                      f"status={rec['status']} retries={rec['retries']}")


if __name__ == "__main__":
    main()
