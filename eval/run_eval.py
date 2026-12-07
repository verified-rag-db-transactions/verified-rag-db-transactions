"""C6 eval run: answer every test item in one mode and write the answers in the C4 harness format.

Usage:
    export VLLM_API_KEY=...   # never commit it
    python eval/run_eval.py --mode verify --items eval/trap_set.csv --items eval/general_set.csv \
                            --out eval/runs/verify.jsonl
    python eval/run_eval.py --mode plain  --items ... --out eval/runs/plain.jsonl
    python eval/run_eval.py --mode plain  --items ... --out eval/runs/plain_budget.jsonl --token-budget 3694   # B4 (#60)
    python eval/run_eval.py --mode verify --items ... --out eval/runs/verify_no_conflicts.jsonl --no-conflicts   # B6
    python eval/run_eval.py --mode verify --items ... --out eval/runs/verify_no_support.jsonl --skip-check support   # B6

A skipped check (--skip-check) is also removed from each claim's `checks` in the record: the checker
still returns its field, but it decided nothing, so it must not count as a failed check (false rejection).

Each item is answered with its own system; PostgreSQL items also pass their version (13, 15 or 17),
SQLite items none (the retriever only takes PostgreSQL versions). Records carry mode "plain" or
"verify", so the harness pairs one plain file with the verify file:
    cat eval/runs/verify.jsonl eval/runs/plain.jsonl > eval/runs/answers.jsonl
    python eval/harness.py judge --answers eval/runs/answers.jsonl --items eval/trap_set.csv ...

`cost` is the system's own cost (tokens, latency, GPU seconds, LLM calls). The optional quote step
(an extra LLM call that picks the verbatim excerpt for each citation, for the faithfulness judge) is
evaluation only; its cost goes to `quote_cost` and is not counted.

Resumable: items already answered with status "ok" in --out are skipped; failed ones are retried.
<out>.meta.json records the commit, retriever and settings of the run. A resume must use the same settings and
commit; --resume-on-new-commit allows a new commit if the answer code (ANSWER_CODE) is unchanged, and records it.
--redo IDS answers finished items again (e.g. one hit by a cold start); the new record replaces the old one.

Run with --workers 1 (the default) for the reported numbers: verify mode has a wall-clock budget
(--budget), so parallel requests that queue on the GPU would change its answers, and latency would
include the queueing.
"""
import argparse, csv, json, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "corpus"))
import config  # noqa: E402
import eval_format  # noqa: E402
import pipeline  # noqa: E402
import verifier  # noqa: E402
from llm import LLM  # noqa: E402
from retrieval import PG_VERSIONS, load_retriever  # noqa: E402


def read_items(paths):
    items = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            items += [{k: r[k] for k in ("item_id", "question", "system", "version", "split")} for r in csv.DictReader(f)]
    ids = [it["item_id"] for it in items]
    if len(ids) != len(set(ids)):
        sys.exit("duplicate item_id across --items files")
    return items


def done_ids(out, mode):
    """Item ids already answered with status ok in this mode."""
    if not out.exists():
        return set()
    done = set()
    for line in out.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r["mode"] == mode and r["status"] == "ok":
                done.add(r["item_id"])
    return done


def item_version(item):
    """The version to pass on: PostgreSQL 13, 15 or 17; None for SQLite."""
    if item["system"] != "postgresql":
        return None
    if item["version"] not in PG_VERSIONS:
        sys.exit(f"{item['item_id']}: PostgreSQL version {item['version']!r} is not one of {PG_VERSIONS}")
    return item["version"]


def commit():
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "app", "corpus"))}


# The code that turns a question into an answer record; a resume on a new commit is allowed only if these are unchanged.
ANSWER_CODE = ["app/pipeline.py", "app/verifier.py", "app/eval_format.py", "app/retrieval.py", "app/llm.py",
               "app/config.py", "app/plain_budget.py", "corpus/hybrid_retriever.py"]


def answer_code_changes(old, new):
    """Files of ANSWER_CODE changed or removed between two commits. A file added after `old` is ignored: the run's
    earlier answers could not have used it, and code that imports it would itself show up as changed."""
    r = subprocess.run(["git", "diff", "--name-only", "--diff-filter=a", old, new, "--", *ANSWER_CODE],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"git diff {old[:7]} {new[:7]} failed: {r.stderr.strip()}")
    return r.stdout.split()


class LockedRetriever:
    """Serializes search() so --workers > 1 does not share the retriever's models across threads."""
    def __init__(self, retriever):
        self.retriever, self.lock = retriever, threading.Lock()

    def search(self, *a, **k):
        with self.lock:
            return self.retriever.search(*a, **k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=("plain", "verify"))
    ap.add_argument("--items", required=True, action="append", help="eval/trap_set.csv, eval/general_set.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=6, help="passages retrieved")
    ap.add_argument("--token-budget", type=int, help="plain mode: as many passages as fit this many tokens "
                    "(plain_budget.budget_answer, B4); --k is then ignored")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--budget", type=float, default=90.0, help="verify mode: wall-clock budget per question (s)")
    ap.add_argument("--max-retries", type=int, default=2, help="verify mode")
    ap.add_argument("--no-conflicts", action="store_true", help="verify mode: skip the conflict check (B6 ablation)")
    ap.add_argument("--skip-check", action="append", default=[], choices=("support", "system_version", "engine_vs_driver"),
                    help="verify mode: ignore this check in pass/retry (B6 ablation); repeatable")
    ap.add_argument("--no-quotes", action="store_true", help="skip the quote step; excerpts are best-matching sentences")
    ap.add_argument("--only", default="", help="comma-separated item ids (for a dry run)")
    ap.add_argument("--redo", default="", help="comma-separated item ids to answer again even if done, e.g. one hit by "
                    "a cold start; the new record replaces the old one in the harness and metrics (last one wins)")
    ap.add_argument("--resume-on-new-commit", action="store_true",
                    help="resume a run started on another commit, if the code that produces answers is unchanged; "
                    "both commits are kept in the meta file")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--allow-bm25", action="store_true", help="run without the hybrid index (not for reported numbers)")
    args = ap.parse_args()
    if args.mode == "verify" and args.token_budget:
        sys.exit("--token-budget is for plain mode")
    if args.mode == "plain" and (args.no_conflicts or args.skip_check):
        sys.exit("--no-conflicts and --skip-check are for verify mode")
    if args.token_budget:
        global plain_budget
        import plain_budget  # app/plain_budget.py (#60)

    items = read_items(args.items)
    if args.only:
        items = [it for it in items if it["item_id"] in args.only.split(",")]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    redo = {i for i in args.redo.split(",") if i}
    unknown = redo - {it["item_id"] for it in items}
    if unknown:
        sys.exit(f"--redo ids not in --items: {sorted(unknown)}")
    todo = [it for it in items if it["item_id"] not in done_ids(out, args.mode) - redo]
    print(f"{len(items)} items, {len(items) - len(todo)} already done, {len(todo)} to run ({args.mode})"
          + (f", {len(redo)} redone" if redo else ""))
    if not todo:
        return

    retriever, retriever_name = load_retriever(config.CHUNKS_PATH)
    if retriever_name != "hybrid" and not args.allow_bm25:
        sys.exit("hybrid index not found next to the chunks: run corpus/prepare_data.py (or pass --allow-bm25)")
    if args.workers > 1:
        retriever = LockedRetriever(retriever)
        print(f"warning: --workers {args.workers}: verify answers and latency are not comparable with a 1-worker run")
    llm = LLM()

    meta = {"mode": args.mode, "items": args.items, "retriever": retriever_name, "llm_model": config.LLM_MODEL,
            "llm_base_url": config.LLM_BASE_URL, "k": None if args.token_budget else args.k,
            "token_budget": args.token_budget, "max_tokens": args.max_tokens,
            "budget_s": args.budget if args.mode == "verify" else None,
            "max_retries": args.max_retries if args.mode == "verify" else None,
            "detect_conflicts": not args.no_conflicts if args.mode == "verify" else None,
            "skip_checks": sorted(args.skip_check) if args.mode == "verify" else None,
            "quotes": not args.no_quotes, "workers": args.workers, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            **commit()}
    meta_path = Path(str(out) + ".meta.json")
    if meta_path.exists():  # resuming: the rest of the run must use the same code and settings
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        changed = [k for k in meta if k not in ("started", "workers", "resumed") and old.get(k) != meta[k]]
        if changed == ["commit"] and args.resume_on_new_commit:
            moved = answer_code_changes(old["commit"], meta["commit"])
            if moved:
                sys.exit(f"{out}: the answer code changed since {old['commit'][:7]} ({', '.join(moved)}); use a new --out")
            resumed = old.get("resumed", []) + [{"commit": meta["commit"], "at": meta["started"],
                                                 "items": [it["item_id"] for it in todo]}]
            meta.update(commit=old["commit"], resumed=resumed)
            print(f"resuming on {resumed[-1]['commit'][:7]} (run started on {old['commit'][:7]}; answer code unchanged)")
        elif changed:
            hint = " (add --resume-on-new-commit if only unrelated code changed)" if changed == ["commit"] else ""
            sys.exit(f"{out} was started with other {', '.join(changed)}: use a new --out or the same settings{hint}")
        else:
            meta["resumed"] = old.get("resumed", [])
        if redo:
            meta["redone"] = old.get("redone", []) + [{"items": sorted(redo), "at": meta["started"]}]
        meta["started"] = old["started"]
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if meta["dirty"]:
        print("warning: app/ or corpus/ has uncommitted changes; the run is not tied to a commit")

    # Wake the GPU first: a cold start takes minutes and would use up verify mode's time budget.
    t0 = time.perf_counter()
    llm.chat([{"role": "user", "content": "ok"}], max_tokens=1)
    print(f"LLM ready after {time.perf_counter() - t0:.0f}s")

    write_lock = threading.Lock()

    def run(item):
        iid, q, system, version = item["item_id"], item["question"], item["system"], item_version(item)
        t0 = time.perf_counter()
        try:
            if args.mode == "verify":
                r = verifier.verified_answer(q, retriever, llm, k=args.k, system=system, version=version,
                                             max_tokens=args.max_tokens, max_retries=args.max_retries,
                                             budget_s=args.budget, detect_conflicts=not args.no_conflicts,
                                             **({"skip_checks": tuple(args.skip_check)} if args.skip_check else {}))
            elif args.token_budget:
                r = plain_budget.budget_answer(q, retriever, llm, args.token_budget, system=system, version=version,
                                               max_tokens=args.max_tokens)
            else:
                r = pipeline.answer(q, retriever, llm, k=args.k, system=system, version=version,
                                    max_tokens=args.max_tokens)
            wall = time.perf_counter() - t0
            system_cost = eval_format.cost(r, wall)
            rec = eval_format.to_eval_record(iid, q, args.mode, r, latency_s=wall, question_system=system,
                                             llm=None if args.no_quotes else llm)
            for c in rec["claims"]:
                c["checks"] = [ch for ch in c["checks"] if ch["check"] not in args.skip_check]
            rec["quote_cost"] = {k: round(rec["cost"][k] - system_cost[k], 3) for k in system_cost}
            rec["cost"] = system_cost
            line = f"{iid} {args.mode} {wall:6.1f}s tokens={system_cost['total_tokens']} retries={rec['retries']}"
        except Exception as e:  # one failed item must not stop the run; rerun to retry it
            rec = eval_format.failed_record(iid, q, args.mode, e)
            line = f"{iid} {args.mode} FAILED {type(e).__name__}: {e}"
        rec.update(split=item["split"], system=system, version=version)
        with write_lock, out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(line, flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, todo))

    failed = len(todo) - len(done_ids(out, args.mode) & {it["item_id"] for it in todo})
    print(f"done; {failed} failed (rerun the same command to retry them)")


if __name__ == "__main__":
    main()
