# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Check the A5 index in data/index/ against data/chunks/chunks.jsonl and print counts.

The embeddings must have one L2-normalized 768-dim row per chunk, in chunk order, built
from the pinned model revision. The retriever must refuse a stale index (chunks changed
after the build). No held-out (trap set) answer may be in the index, and the sample
queries must not copy a Stack Exchange title. Then a self-retrieval test: for 50 random
chunks (fixed seed) the query is the chunk's section or title plus the first sentence
of its text, and the chunk must be in the hybrid top 10 for at least SELF_MIN of them.
The system filter must never return a chunk of the other system. Determinism: 256 chunks
(the longest 32 plus a seeded draw) are re-embedded and must match their stored rows, and
a second BM25 build must give identical scores.

Usage: python corpus/check_index.py [index_dir]
"""
import collections
import csv
import hashlib
import json
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import hybrid_retriever as hr
from build_chunks import OUT as CHUNKS, indexed_answers
from common import ROOT

INDEX = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "index"
SEED = 6120
SELF_N = 50
SELF_K = 10
# The query is copied from the chunk, so a working index finds it almost always. Expected
# misses are chunks with a near-identical twin: the same function in PostgreSQL 13, 15 and 17,
# or a test-file header repeated across SQLite tests. 90% leaves room for those. The hybrid
# rate alone does not prove the embeddings are right: with the rows shuffled, BM25 and the
# reranker still found 50/50 while dense alone found 0/50. So the dense list is checked on
# its own as well (rows out of order, another model or a missing query instruction fail it).
SELF_MIN = 0.90
DENSE_SELF_MIN = 0.80
NGRAM = 5   # a sample query may not share a run of this many words with a Stack Exchange title
REEMBED_N, REEMBED_LONG, REEMBED_TOL = 256, 32, 1e-4

for p in (INDEX / "meta.json", INDEX / "embeddings.npy"):
    assert p.exists(), f"missing {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}: run corpus/build_index.py"

raw = CHUNKS.read_bytes()
chunks = [json.loads(line) for line in raw.decode("utf-8").split("\n") if line]
ids = [c["chunk_id"] for c in chunks]
meta = json.loads((INDEX / "meta.json").read_text(encoding="utf-8"))
emb = np.load(INDEX / "embeddings.npy")

# the index belongs to this chunks file, row for row
assert meta["chunk_count"] == len(chunks), f"stale index: {meta['chunk_count']} rows in meta, {len(chunks)} chunks"
assert meta["chunks_sha256"] == hashlib.sha256(raw).hexdigest(), "stale index: chunks.jsonl changed since the build"
assert meta["chunk_ids_sha256"] == hr.ids_sha256(ids), "stale index: chunk ids or order changed"
assert emb.shape == (len(chunks), hr.EMBED_DIM) and meta["dim"] == hr.EMBED_DIM == 768, emb.shape
assert emb.dtype == np.float32, emb.dtype
assert np.isfinite(emb).all(), "non-finite embedding"
norms = np.linalg.norm(emb, axis=1)
assert np.abs(norms - 1).max() < 1e-3, f"rows not L2-normalized: {norms.min()}..{norms.max()}"
assert meta["embeddings_sha256"] == hashlib.sha256((INDEX / "embeddings.npy").read_bytes()).hexdigest(), \
    "embeddings.npy differs from the file the build wrote"

# models: pinned revisions, and the index was built with the revision the retriever uses
HEX40 = re.compile(r"[0-9a-f]{40}")
assert meta["embed_model"] == hr.EMBED_MODEL and meta["embed_revision"] == hr.EMBED_REVISION, \
    "index built with another embedding model or revision"
assert HEX40.fullmatch(hr.EMBED_REVISION), hr.EMBED_REVISION
for name, rev in hr.RERANKERS.items():
    assert HEX40.fullmatch(rev), (name, rev)
assert hr.DEFAULT_RERANKER in hr.RERANKERS
assert meta["max_seq_length"] == hr.MAX_SEQ_LENGTH and meta["normalized"] is True
for lib in ("python", "numpy", "torch", "transformers", "sentence-transformers"):
    assert meta["versions"].get(lib), f"meta has no version for {lib}"

# no held-out answer or question, and nothing outside the curated list, is in the index
with open(ROOT / "corpus" / "stackexchange_holdout_ids.csv", newline="", encoding="utf-8") as f:
    held = list(csv.DictReader(f))
with open(ROOT / "corpus" / "stackexchange_ids.csv", newline="", encoding="utf-8") as f:
    listed = list(csv.DictReader(f))
se = [c for c in chunks if c["source_type"] == "stackexchange"]
se_answers = {(c["site"], c["answer_id"]) for c in se}
se_questions = {(c["site"], c["question_id"]) for c in se}
assert held and not se_answers & {(r["site"], int(r["answer_id"])) for r in held}, "held-out answer indexed"
assert not se_questions & {(r["site"], int(r["question_id"])) for r in held}, "held-out question indexed"
assert se_answers == indexed_answers(), "indexed answers differ from stackexchange_ids.csv"

# sample queries: new questions, not copied from a Stack Exchange title (held out or indexed)
def ngrams(text):
    w = hr.tokenize(text)
    return {tuple(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1)}

samples = [line.split("\t", 1) for line in
           (ROOT / "corpus" / "sample_queries.txt").read_text(encoding="utf-8").splitlines()
           if line.strip() and not line.startswith("#")]
assert len(samples) == 10 and all(s in ("postgresql", "sqlite", "both") for s, _ in samples), samples
title_grams = {"held out": set(), "indexed": set()}
for r in held:
    title_grams["held out"] |= ngrams(r["question_title"])
for r in listed:
    title_grams["indexed"] |= ngrams(r["question_title"])
for _, q in samples:
    for kind, grams in title_grams.items():
        shared = ngrams(q) & grams
        assert not shared, f"sample query shares {NGRAM} words with a {kind} title: {q!r} {sorted(shared)[:1]}"

# the retriever refuses a stale index: a changed chunks file, and a meta from another build
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "chunks.jsonl").write_bytes(raw[:raw.rindex(b"\n", 0, len(raw) - 1) + 1])   # last chunk dropped
    try:
        hr.load_index(tmp / "chunks.jsonl", INDEX)
        raise AssertionError("loaded an index for a different chunks file")
    except hr.StaleIndexError as e:
        stale_msg = str(e)
    (tmp / "index").mkdir()
    (tmp / "index" / "meta.json").write_text(json.dumps({**meta, "embed_revision": "0" * 40}), encoding="utf-8")
    (tmp / "index" / "embeddings.npy").write_bytes((INDEX / "embeddings.npy").read_bytes())
    try:
        hr.load_index(CHUNKS, tmp / "index")
        raise AssertionError("loaded an index built with another model revision")
    except hr.StaleIndexError:
        pass

# self-retrieval with the hybrid retriever, and the system filter
t = time.perf_counter()
r = hr.HybridRetriever.from_dir(INDEX, CHUNKS)
load_s = time.perf_counter() - t


def self_query(c):
    first = re.split(r"(?<=[.!?])\s+", " ".join(c["text"].split()), maxsplit=1)[0][:300]
    return f"{c['section'] or c['title']} {first}"


picked = random.Random(SEED).sample(range(len(chunks)), SELF_N)
found, misses, times = 0, [], []
for i in picked:
    t = time.perf_counter()
    hits = r.search(self_query(chunks[i]), k=SELF_K)
    times.append(time.perf_counter() - t)
    if chunks[i]["chunk_id"] in [h["chunk_id"] for h in hits]:
        found += 1
    else:
        misses.append(chunks[i]["chunk_id"])
rate = found / SELF_N
assert rate >= SELF_MIN, f"self-retrieval {found}/{SELF_N} in top {SELF_K}, below {SELF_MIN:.0%}: {misses}"
dense_found = sum(i in r._dense(self_query(chunks[i]), r.allowed[None])[:SELF_K] for i in picked)
bm25_found = sum(i in r._bm25(self_query(chunks[i]), r.allowed[None])[:SELF_K] for i in picked)
assert dense_found / SELF_N >= DENSE_SELF_MIN, f"dense-only self-retrieval {dense_found}/{SELF_N}"

wrong = checked = 0
for i in picked[:10]:
    for system in ("postgresql", "sqlite"):
        hits = r.search(self_query(chunks[i]), k=SELF_K, system=system)
        assert hits, (system, chunks[i]["chunk_id"])
        wrong += sum(h["system"] not in (system, "both") for h in hits)
        checked += len(hits)
assert wrong == 0, f"{wrong} results of the wrong system"

# determinism without a full rebuild: re-embed the REEMBED_LONG longest passages (most truncation
# and padding) plus seeded random chunks with the pinned model and compare with the stored rows.
# The rows are unit vectors; float32 differences from other batch shapes are far below REEMBED_TOL,
# while another model, revision or passage text moves components by orders of magnitude more.
t = time.perf_counter()
by_len = sorted(range(len(chunks)), key=lambda i: (-len(hr.passage_text(chunks[i])), i))
longest = by_len[:REEMBED_LONG]
redo = longest + random.Random(SEED + 1).sample(by_len[REEMBED_LONG:], REEMBED_N - REEMBED_LONG)
fresh = r.embedder.encode([hr.passage_text(chunks[i]) for i in redo], batch_size=32, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
reembed_diff = float(np.abs(fresh - emb[redo]).max())
reembed_cos = float((fresh * emb[redo]).sum(axis=1).min())
reembed_s = time.perf_counter() - t
assert reembed_diff < REEMBED_TOL, f"re-embedded rows differ from the index by {reembed_diff}"

# BM25 is rebuilt from the chunks at load time; a second build must score every chunk the same
bm25_again = hr.BM25Okapi([hr.tokenize(hr.passage_text(c)) for c in chunks])
assert bm25_again.idf == r.bm25.idf and bm25_again.doc_len == r.bm25.doc_len, "BM25 differs between builds"
for _, q in samples:
    assert np.array_equal(bm25_again.get_scores(hr.tokenize(q)), r.bm25.get_scores(hr.tokenize(q))), q

print("index", INDEX.relative_to(ROOT) if INDEX.is_relative_to(ROOT) else INDEX,
      "rows", emb.shape[0], "dim", emb.shape[1], "norm min/max", f"{norms.min():.6f}/{norms.max():.6f}")
print("embed model", meta["embed_model"], meta["embed_revision"], "built in", meta["build_seconds"], "s")
print("rerankers pinned", hr.RERANKERS, "in use", r.reranker_name)
print("held-out answers indexed 0 of", len(held), "; indexed answers", len(se_answers), "= stackexchange_ids.csv")
print("sample queries", len(samples), dict(collections.Counter(s for s, _ in samples)),
      f"; none shares {NGRAM} words with a Stack Exchange title")
print("stale index refused:", stale_msg)
print(f"self-retrieval {found}/{SELF_N} = {rate:.0%} in top {SELF_K} (min {SELF_MIN:.0%}); misses {misses}; "
      f"dense alone {dense_found}/{SELF_N} (min {DENSE_SELF_MIN:.0%}), BM25 alone {bm25_found}/{SELF_N}")
print("system filter: 0 wrong-system results in", checked, "hits checked")
print(f"load {load_s:.1f} s; search median {sorted(times)[len(times) // 2]:.2f} s, max {max(times):.2f} s")
print(f"re-embedded {len(redo)} chunks ({REEMBED_LONG} longest + {REEMBED_N - REEMBED_LONG} random) in {reembed_s:.0f} s: "
      f"max abs diff {reembed_diff:.2e} (max {REEMBED_TOL:.0e}), min cosine {reembed_cos:.7f}")
print("BM25 rebuilt: idf, doc lengths and scores for the", len(samples), "sample queries identical")
print("check_index passed")
