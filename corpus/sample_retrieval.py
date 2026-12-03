# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Print the hybrid top 5 for each query in corpus/sample_queries.txt, with per-query latency.

Queries run without the system filter, so a hit from the other system shows up (marked
WRONG-SYSTEM) instead of being hidden; --filter passes each query's system instead.
A hit whose text is the same in several PostgreSQL versions (collapsed by the retriever) lists them.
The last line is a sha256 of every query's ranked chunk ids, to compare runs.
The reranker comes from RERANK_MODEL (see hybrid_retriever.py). --index reads the index
from another directory (default data/index/).

Usage: python corpus/sample_retrieval.py [--filter] [--index DIR]
"""
import hashlib
import json
import sys
import time
from pathlib import Path

from hybrid_retriever import HybridRetriever

ROOT = Path(__file__).resolve().parent.parent
K = 5


def main():
    args = sys.argv[1:]
    use_filter = "--filter" in args
    index = Path(args[args.index("--index") + 1]) if "--index" in args else ROOT / "data" / "index"
    queries = [line.split("\t", 1) for line in
               (ROOT / "corpus" / "sample_queries.txt").read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("#")]
    t = time.perf_counter()
    r = HybridRetriever.from_dir(index, ROOT / "data" / "chunks" / "chunks.jsonl")
    print(f"reranker {r.reranker_name}; loaded in {time.perf_counter() - t:.1f} s; filter {use_filter}; index {index}")
    r.search("warm up", k=1)
    ranked, totals, reranks = [], [], []
    for n, (system, query) in enumerate(queries, 1):
        hits = r.search(query, k=K, system=system if use_filter and system != "both" else None)
        tm = r.last_timings
        totals.append(tm["total_s"])
        reranks.append(tm["rerank_s"])
        ranked.append([h["chunk_id"] for h in hits])
        print(f"\nQ{n} [{system}] {query}")
        print(f"   bm25 {tm['bm25_s']:.3f} s, dense {tm['dense_s']:.3f} s, rerank {tm['rerank_s']:.3f} s, "
              f"total {tm['total_s']:.3f} s")
        for i, h in enumerate(hits, 1):
            wrong = system != "both" and h["system"] not in (system, "both")
            label = h["section"] or h["title"]
            print(f"  {i}. {h['retrieval_score']:7.3f}  bm25 {h['bm25_rank'] or '-':>2} dense {h['dense_rank'] or '-':>2}  "
                  f"{h['system']} {h['version'] or '-'}{'  WRONG-SYSTEM' if wrong else ''}"
                  + (f"  same text in {'/'.join(v['version'] for v in h['versions'])}" if len(h["versions"]) > 1 else ""))
            print(f"     {h['chunk_id']}")
            print(f"     {label[:110]}")
            print(f"     {h['url']}")
    s = sorted(totals)
    print(f"\nper query, {len(s)} queries: total median {s[len(s) // 2]:.3f} s, max {s[-1]:.3f} s; "
          f"rerank median {sorted(reranks)[len(s) // 2]:.3f} s, max {max(reranks):.3f} s")
    print("results sha256", hashlib.sha256(json.dumps(ranked).encode()).hexdigest())


if __name__ == "__main__":
    main()
