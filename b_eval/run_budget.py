"""B4: run plain mode at the verified token budget and write the eval-format file.

    VLLM_API_KEY=... python b_eval/run_budget.py                      # budget from the dev run (see --budget-from)
    VLLM_API_KEY=... python b_eval/run_budget.py --tokens 3694        # or a fixed budget

The budget is the mean tokens that verified mode spent per question on the 10 development questions (draft, checks
and retries; the eval-format quote call is added to both modes and not counted). Do not set it from the test sets.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import config  # noqa: E402
import eval_format  # noqa: E402
import plain_budget  # noqa: E402
from llm import LLM  # noqa: E402
from retrieval import load_retriever  # noqa: E402


def budget_from(path):
    """Mean tokens per question of the verified records in a run_sample.py raw output."""
    rows = [json.loads(line) for line in open(path)]
    return round(statistics.mean(sum(r["usage"].values()) for r in rows if r["mode"] == "verified"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "b_eval" / "sample_questions.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--tokens", type=int, default=0, help="token budget per question")
    ap.add_argument("--budget-from", default=str(ROOT / "b_eval" / "results" / "sample.jsonl"),
                    help="run_sample.py raw output of the dev questions, used when --tokens is not given")
    ap.add_argument("--eval-out", default=str(ROOT / "b_eval" / "results" / "plain_budget_eval.jsonl"))
    ap.add_argument("--no-quotes", action="store_true")
    args = ap.parse_args()

    budget = args.tokens or budget_from(args.budget_from)
    qs = json.load(open(args.questions))
    if args.only:
        qs = [q for q in qs if q["id"] in args.only.split(",")]
    retriever, kind = load_retriever(config.CHUNKS_PATH)
    llm = LLM()
    print(f"budget {budget} tokens per question, retriever {kind}")
    Path(args.eval_out).parent.mkdir(parents=True, exist_ok=True)
    total = []
    with open(args.eval_out, "w") as ef:
        for q in qs:
            t0 = time.perf_counter()
            try:
                r = plain_budget.budget_answer(q["question"], retriever, llm, budget)
            except Exception as e:
                ef.write(json.dumps(eval_format.failed_record(q["id"], q["question"], "plain", e)) + "\n")
                print(f"{q['id']} FAILED {type(e).__name__}: {e}")
                continue
            ef.write(json.dumps(eval_format.to_eval_record(q["id"], q["question"], "plain", r, latency_s=time.perf_counter() - t0,
                                                           llm=None if args.no_quotes else llm)) + "\n")
            ef.flush()
            total.append(r["budget"]["tokens"])
            print(f"{q['id']} passages={r['budget']['passages']:2d} tokens={r['budget']['tokens']:5d} ({r['budget']['tokens'] / budget:.0%} of budget)")
    if total:
        print(f"mean {statistics.mean(total):.0f} tokens vs budget {budget}")


if __name__ == "__main__":
    main()
