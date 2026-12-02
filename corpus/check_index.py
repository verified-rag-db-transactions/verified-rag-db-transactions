# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""Check the A5 index in data/index/ against data/chunks/chunks.jsonl and print counts.

The embeddings must have one L2-normalized 768-dim row per chunk, in chunk order, built
from the pinned model revision with the current passage text and query instruction
(format_sha256), and embeddings.npy must be the file the build wrote (embeddings_sha256).
The retriever must refuse a stale index: changed chunks, another revision, an altered or
missing embeddings_sha256 or format_sha256, a changed embeddings.npy, passage text or query
instruction. Library versions in meta.json and in this environment must equal the pins in
requirements.txt. The embedder and the default reranker must be in the local Hugging Face
cache at their pinned revisions (config and weights present, each file hashed against its
blob name where the cache stores blobs by hash); bge-reranker-base is only reported. No held-out (trap set)
answer may be in the index, and the sample queries must not copy a Stack Exchange title.

Then retrieval: for 50 random chunks (fixed seed) the query is the chunk's section or title
plus the first sentence of its text, and the chunk must be in the hybrid top 10 for at least
SELF_MIN of them (BM25 alone also finds almost all, so this is a wiring test, not a quality
measure). search() must treat system "" as None, reject unknown systems and k < 1, rerank
max(30, k) candidates, and return k hits. The system filter must never return a chunk of
the other system, must be applied before the top-50 cut (the filtered first-stage lists are
the top 50 of the allowed chunks, and a query whose unfiltered top 50 holds few chunks of
the filtered system still gets k of them), and must keep "both" chunks under either system.
PostgreSQL chunks of the same page or file with the same text in several versions must come
back as one hit: the version passed as version=, else the one the query names (query_version),
else the newest, with a `versions` list of every version and chunk id of that text, and still k hits.
version= is also a filter: it keeps PostgreSQL doc and code chunks of that version only, before the
top-50 cut (the filtered first-stage lists are the top 50 of the allowed chunks, and every hit's
ranks are its ranks in them), never returns PostgreSQL doc or code of another version, still
returns k hits, keeps Stack Exchange answers and SQLite chunks, combines with system=, and has no
effect with system="sqlite". A version named only in the query does not filter.
Determinism: 256 chunks (the longest 32 plus a seeded draw) are re-embedded and must match
their stored rows, and a second BM25 build must give identical scores.

Usage: python corpus/check_index.py [index_dir]
"""
import collections
import csv
import hashlib
import json
import os
import platform
import random
import re
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

import hybrid_retriever as hr
from build_chunks import OUT as CHUNKS, indexed_answers
from build_index import LIBS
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
NEW_META_KEYS = ("embeddings_sha256", "format_sha256", "query_instruction")


def rel(p):
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


for p in (INDEX / "meta.json", INDEX / "embeddings.npy"):
    assert p.exists(), f"missing {rel(p)}: run corpus/build_index.py"

raw = CHUNKS.read_bytes()
chunks = [json.loads(line) for line in raw.decode("utf-8").split("\n") if line]
ids = [c["chunk_id"] for c in chunks]
meta = json.loads((INDEX / "meta.json").read_text(encoding="utf-8"))
emb_bytes = (INDEX / "embeddings.npy").read_bytes()
emb = np.load(INDEX / "embeddings.npy")

# an index from before embeddings_sha256 / format_sha256 were checked must be rebuilt, and the
# retriever itself must say so (not only this script)
missing = [key for key in NEW_META_KEYS if key not in meta]
if missing:
    try:
        hr.load_index(CHUNKS, INDEX)
        loader = "hybrid_retriever.load_index LOADED it"
    except hr.StaleIndexError as e:
        loader = f"hybrid_retriever.load_index refused it: {e}"
    raise AssertionError(f"{rel(INDEX / 'meta.json')} has no {', '.join(missing)}: the index was built by an "
                         f"older build_index.py, rebuild it with corpus/build_index.py. {loader}")

# the retriever's own load check passes on this index (and how long it takes)
t = time.perf_counter()
hr.load_index(CHUNKS, INDEX)
load_index_s = time.perf_counter() - t

# the index belongs to this chunks file, row for row
assert meta["chunk_count"] == len(chunks), f"stale index: {meta['chunk_count']} rows in meta, {len(chunks)} chunks"
assert meta["chunks_sha256"] == hashlib.sha256(raw).hexdigest(), "stale index: chunks.jsonl changed since the build"
assert meta["chunk_ids_sha256"] == hr.ids_sha256(ids), "stale index: chunk ids or order changed"
assert emb.shape == (len(chunks), hr.EMBED_DIM) and meta["dim"] == hr.EMBED_DIM == 768, emb.shape
assert emb.dtype == np.float32, emb.dtype
assert np.isfinite(emb).all(), "non-finite embedding"
norms = np.linalg.norm(emb, axis=1)
assert np.abs(norms - 1).max() < 1e-3, f"rows not L2-normalized: {norms.min()}..{norms.max()}"
assert meta["embeddings_sha256"] == hashlib.sha256(emb_bytes).hexdigest(), \
    "embeddings.npy differs from the file the build wrote"
assert meta["query_instruction"] == hr.QUERY_INSTRUCTION, "index meta has another query instruction"

# models: pinned revisions, and the index was built with the revision the retriever uses
HEX40 = re.compile(r"[0-9a-f]{40}")
assert meta["embed_model"] == hr.EMBED_MODEL and meta["embed_revision"] == hr.EMBED_REVISION, \
    "index built with another embedding model or revision"
assert HEX40.fullmatch(hr.EMBED_REVISION), hr.EMBED_REVISION
for name, rev in hr.RERANKERS.items():
    assert HEX40.fullmatch(rev), (name, rev)
assert hr.DEFAULT_RERANKER in hr.RERANKERS
assert meta["max_seq_length"] == hr.MAX_SEQ_LENGTH and meta["normalized"] is True

# library versions: requirements.txt pins every library the index depends on, this environment
# has exactly those versions, and meta.json recorded the same ones at build time
pins = {}
for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
    m = re.fullmatch(r"([A-Za-z0-9_.\-]+)==(\S+)", line.split("#", 1)[0].strip())
    if m:
        pins[re.sub(r"[-_.]+", "-", m[1].lower())] = m[2]
assert platform.python_version().startswith("3.12.") and meta["versions"]["python"].startswith("3.12."), \
    (platform.python_version(), meta["versions"]["python"])
version_problems = []
for lib in LIBS:
    installed = version(lib)
    if lib not in pins:
        version_problems.append(f"{lib} not pinned in requirements.txt")
    elif installed.split("+")[0] != pins[lib]:
        version_problems.append(f"{lib} {installed} installed, {pins[lib]} pinned")
    if meta["versions"].get(lib) != installed:
        version_problems.append(f"{lib} {meta['versions'].get(lib)} in meta.json, {installed} installed")
assert not version_problems, "; ".join(version_problems)

# every pinned model revision is complete in the local cache: the snapshot directory named by the
# commit exists, has its config and weights, and every file hashes to its blob name (sha256 for
# LFS files, git blob sha1 for the rest). bge-reranker-base is checked this way without loading it.
from huggingface_hub.constants import HF_HUB_CACHE   # noqa: E402  (installed with sentence-transformers)


def snapshot_status(repo, rev):
    snap = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    if not snap.is_dir():
        return None, f"not in the cache {HF_HUB_CACHE}"
    files = sorted(p for p in snap.rglob("*") if p.is_file())
    names = {p.name for p in files}
    assert "config.json" in names and names & {"model.safetensors", "pytorch_model.bin"}, (repo, sorted(names))
    verified = 0
    for p in files:
        if not p.is_symlink():
            continue   # caches without symlinks (Windows without developer mode) keep no blob names
        # the snapshot link names the repo blob (huggingface_hub 2 may link that on to a shared blob)
        blob, data = Path(os.readlink(p)).name, p.read_bytes()
        if len(blob) == 64:
            got = hashlib.sha256(data).hexdigest()
        else:
            got = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        assert got == blob, f"{repo}@{rev}: {p.relative_to(snap)} hashes to {got}, blob {blob}"
        verified += 1
    return verified, f"{len(files)} files, {verified} hash-verified"


t = time.perf_counter()
snapshots = {}
for repo, rev in {hr.EMBED_MODEL: hr.EMBED_REVISION, **hr.RERANKERS}.items():
    verified, snapshots[repo] = snapshot_status(repo, rev)
    if repo in (hr.EMBED_MODEL, hr.DEFAULT_RERANKER):
        assert verified is not None, f"{repo}@{rev} {snapshots[repo]}"
snapshot_s = time.perf_counter() - t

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
assert len(samples) == 12 and all(s in ("postgresql", "sqlite", "both") for s, _ in samples), samples
title_grams = {"held out": set(), "indexed": set()}
for r in held:
    title_grams["held out"] |= ngrams(r["question_title"])
for r in listed:
    title_grams["indexed"] |= ngrams(r["question_title"])
for _, q in samples:
    for kind, grams in title_grams.items():
        shared = ngrams(q) & grams
        assert not shared, f"sample query shares {NGRAM} words with a {kind} title: {q!r} {sorted(shared)[:1]}"

# the retriever refuses a stale index. Each case loads a copy of the index with one thing changed;
# the unchanged copy must load, so a refusal comes from the change and not from the copy.
refusals = {}
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "chunks.jsonl").write_bytes(raw[:raw.rindex(b"\n", 0, len(raw) - 1) + 1])   # last chunk dropped
    (tmp / "index").mkdir()

    def attempt(case, meta_copy=None, emb_copy=None, chunks_path=CHUNKS):
        (tmp / "index" / "meta.json").write_text(json.dumps(meta if meta_copy is None else meta_copy), encoding="utf-8")
        (tmp / "index" / "embeddings.npy").write_bytes(emb_bytes if emb_copy is None else emb_copy)
        try:
            hr.load_index(chunks_path, tmp / "index")
            refusals[case] = None
        except hr.StaleIndexError as e:
            refusals[case] = str(e)

    def without(key):
        return {k: v for k, v in meta.items() if k != key}

    attempt("control: unchanged copy")
    assert refusals.pop("control: unchanged copy") is None, "an unchanged copy of the index was refused"
    attempt("chunks file changed (last chunk dropped)", chunks_path=tmp / "chunks.jsonl")
    attempt("embed_revision altered", {**meta, "embed_revision": "0" * 40})
    attempt("max_seq_length altered", {**meta, "max_seq_length": 256})
    attempt("embeddings_sha256 altered", {**meta, "embeddings_sha256": "0" * 64})
    attempt("format_sha256 altered", {**meta, "format_sha256": "0" * 64})
    attempt("embeddings_sha256 missing (old meta)", without("embeddings_sha256"))
    attempt("format_sha256 missing (old meta)", without("format_sha256"))
    flipped = bytearray(emb_bytes)
    flipped[-4] ^= 0x01   # lowest mantissa bit of the last float (little-endian): same shape, dtype and norm
    attempt("embeddings.npy changed by one bit", emb_copy=bytes(flipped))
    orig_passage_text, orig_instruction = hr.passage_text, hr.QUERY_INSTRUCTION
    try:
        hr.passage_text = lambda c: orig_passage_text(c).replace(" ", "\n", 1)
        attempt("passage_text changed (one space)")
    finally:
        hr.passage_text = orig_passage_text
    try:
        hr.QUERY_INSTRUCTION = orig_instruction.rstrip()
        attempt("QUERY_INSTRUCTION changed (trailing space)")
    finally:
        hr.QUERY_INSTRUCTION = orig_instruction
loaded = [case for case, err in refusals.items() if err is None]
assert not loaded, f"stale index loaded in {len(loaded)} of {len(refusals)} cases: {loaded}"
assert all("rebuild" in err for err in refusals.values()), refusals
assert "embeddings_sha256" in refusals["embeddings_sha256 missing (old meta)"]
assert "format_sha256" in refusals["format_sha256 missing (old meta)"]

# self-retrieval with the hybrid retriever
t = time.perf_counter()
r = hr.HybridRetriever.from_dir(INDEX, CHUNKS)
load_s = time.perf_counter() - t


def self_query(c):
    first = re.split(r"(?<=[.!?])\s+", " ".join(c["text"].split()), maxsplit=1)[0][:300]
    return f"{c['section'] or c['title']} {first}"


# PostgreSQL versions: chunks of the same page or file with the same text in 13, 15 and 17 are one
# search candidate (Quanxing, PR #43: the three copies took slots a cross-system question needs).
# Computed here independently of the retriever: the twins of a chunk are the PostgreSQL chunks with
# its source type, page or file path (version directory removed) and exact text.
def page_key(c):
    return c["path"].replace(f"/{c['system']}/{c['version']}/", "/", 1)


def vkey(v):
    return tuple(int(x) for x in v.split("."))


twins = collections.defaultdict(list)
for i, c in enumerate(chunks):
    if c["system"] == "postgresql" and c["version"] is not None:   # docs and code; answers have no version
        twins[(c["source_type"], page_key(c), c["text"])].append(i)
expected_versions = {}
for members in twins.values():
    vs = [chunks[i]["version"] for i in members]
    assert len(vs) == len(set(vs)), f"same text twice in one version: {[chunks[i]['chunk_id'] for i in members]}"
    listing = [{"version": chunks[i]["version"], "chunk_id": chunks[i]["chunk_id"]}
               for i in sorted(members, key=lambda i: vkey(chunks[i]["version"]))]
    for i in members:
        expected_versions[chunks[i]["chunk_id"]] = listing
for c in chunks:
    if c["chunk_id"] not in expected_versions:   # SQLite (one version) and Stack Exchange (none)
        expected_versions[c["chunk_id"]] = [] if c["version"] is None else \
            [{"version": c["version"], "chunk_id": c["chunk_id"]}]
twin_groups = [m for m in twins.values() if len(m) > 1]
twin_chunks = sum(len(m) for m in twin_groups)


def hit_key(h):
    return (h["source_type"], page_key(h), h["text"]) if h["system"] == "postgresql" and h["version"] else h["chunk_id"]


collapsed_checked = 0


def assert_collapsed(hits, where):
    """No text twice among the hits, and each hit lists every version of its text."""
    global collapsed_checked
    keys = [hit_key(h) for h in hits]
    assert len(keys) == len(set(keys)), f"{where}: the same text in two versions"
    for h in hits:
        assert h["versions"] == expected_versions[h["chunk_id"]], (where, h["chunk_id"], h["versions"])
    collapsed_checked += len(hits)


def covers(hits, chunk_id):
    return any(chunk_id == h["chunk_id"] or chunk_id in [v["chunk_id"] for v in h["versions"]] for h in hits)


picked = random.Random(SEED).sample(range(len(chunks)), SELF_N)
found, found_as_twin, misses, times = 0, 0, [], []
for i in picked:
    t = time.perf_counter()
    hits = r.search(self_query(chunks[i]), k=SELF_K)
    times.append(time.perf_counter() - t)
    assert_collapsed(hits, chunks[i]["chunk_id"])
    if covers(hits, chunks[i]["chunk_id"]):   # itself, or the kept version of its text
        found += 1
        found_as_twin += chunks[i]["chunk_id"] not in [h["chunk_id"] for h in hits]
    else:
        misses.append(chunks[i]["chunk_id"])
rate = found / SELF_N
assert rate >= SELF_MIN, f"self-retrieval {found}/{SELF_N} in top {SELF_K}, below {SELF_MIN:.0%}: {misses}"
dense_found = sum(i in r._dense(self_query(chunks[i]), r.allowed[None])[:SELF_K] for i in picked)
bm25_found = sum(i in r._bm25(self_query(chunks[i]), r.allowed[None])[:SELF_K] for i in picked)
assert dense_found / SELF_N >= DENSE_SELF_MIN, f"dense-only self-retrieval {dense_found}/{SELF_N}"

# search(): system "" means no filter (as in app/retrieval.py), unknown systems and k < 1 are
# errors, the default reranks RERANK_TOP, and k above it reranks k candidates and returns k hits
q0 = samples[0][1]


def ranked(hits):
    return [(h["chunk_id"], h["retrieval_score"]) for h in hits]


base = r.search(q0)
assert len(base) == 6 and r.last_timings["reranked"] == hr.RERANK_TOP, (len(base), r.last_timings)
assert ranked(r.search(q0)) == ranked(base), "the same search gave another result"
assert ranked(r.search(q0, system="")) == ranked(base), 'system="" differs from system=None'
assert ranked(r.search(q0, k=6, system=None)) == ranked(base)
for bad in ("mysql", "both", "PostgreSQL", " sqlite"):
    try:
        r.search(q0, system=bad)
        raise AssertionError(f"system {bad!r} accepted")
    except ValueError:
        pass
for bad in (0, -1):
    try:
        r.search(q0, k=bad)
        raise AssertionError(f"k={bad} accepted")
    except ValueError:
        pass
big_k = {}
for k in (hr.RERANK_TOP + 10, hr.FIRST_STAGE_K + 10):
    hits = r.search(q0, k=k)
    scores = [h["retrieval_score"] for h in hits]
    assert len(hits) == k == len({h["chunk_id"] for h in hits}), (k, len(hits))
    assert r.last_timings["reranked"] == k, (k, r.last_timings)
    assert scores == sorted(scores, reverse=True), k
    assert_collapsed(hits, f"k={k}")
    big_k[k] = r.last_timings["reranked"]

# version collapse. query_version finds the version a query names.
VERSION_CASES = {"In PostgreSQL 13, can I COMMIT in a procedure?": "13", "Postgres 15 autovacuum": "15",
                 "PG17 savepoints": "17", "pg 13 row locks": "13", "postgresql 13.4 VACUUM": "13",
                 "Postgres v15": "15", "PostgreSQL version 13 savepoints": "13", "Postgres 9.6 VACUUM": None,
                 "PostgreSQL 16 MERGE": None, "SQLite 3.54.1 WAL mode": None, "page 15 of the manual": None,
                 "how does VACUUM work": None,
                 # only a version named with the product counts: a bare "version N" / "vN" is often a
                 # client or another product's version, so it never counts (pass version= instead)
                 "Npgsql version 15 with PostgreSQL 13": "13", "node-postgres v13": None,
                 "Npgsql version 15": None, "pg_dump 13 options": None,
                 "with v13 of node-postgres": None, "version 13 of pgbouncer with PostgreSQL": None,
                 "tested on version 15 of SQLite and Postgres": None,
                 "since version 17, does PostgreSQL allow it?": None, "In version 15, can VACUUM run in a transaction?": None}
for q, v in VERSION_CASES.items():
    assert hr.query_version(q, r.pg_versions) == v, (q, hr.query_version(q, r.pg_versions), v)
assert r.pg_versions == ["13", "15", "17"], r.pg_versions
for bad in ("16", "3.54.1", "latest"):
    try:
        r.search(q0, version=bad)
        raise AssertionError(f"version {bad!r} accepted")
    except ValueError:
        pass
assert ranked(r.search(q0, version=None)) == ranked(base) and ranked(r.search(q0, version="")) == ranked(base)
assert_collapsed(base, "q0")


def fused_order(q, allowed):
    """The fused candidate list before the collapse, recomputed here from the first-stage lists."""
    fused = {}
    for lst in (r._bm25(q, allowed), r._dense(q, allowed)):
        for rank, i in enumerate(lst, 1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (hr.RRF_K + rank)
    return sorted(fused, key=lambda i: (-fused[i], i))


# a text in all three versions, all three in the fused top RERANK_TOP of its own query: it comes back
# once; the query naming 13 keeps the 13 chunk, version="15" keeps 15 (and wins over the query), no
# version keeps 17; `versions` lists all three; k hits are still returned
triples = sorted((m for m in twin_groups if len(m) == 3), key=lambda m: m[-1])
collapse_case = None
for members in triples:
    by_v = {chunks[i]["version"]: chunks[i]["chunk_id"] for i in members}
    q = self_query(chunks[members[-1]])
    top = fused_order(q, r.allowed[None])[:hr.RERANK_TOP]
    if not all(i in top for i in members):
        continue
    runs = {"17": r.search(q, k=SELF_K), "13": r.search(f"In PostgreSQL 13: {q}", k=SELF_K),
            "15": r.search(f"In PostgreSQL 13: {q}", k=SELF_K, version="15"), "15 kw": r.search(q, k=SELF_K, version=15)}
    kept = {name: [h for h in hits if h["chunk_id"] in by_v.values()] for name, hits in runs.items()}
    if not all(kept.values()):
        continue   # the text is not in the top k of one of the queries: try the next group
    for name, hits in runs.items():
        assert len(hits) == SELF_K, (name, len(hits))
        assert_collapsed(hits, f"collapse {name}")
        assert len(kept[name]) == 1, (name, [h["chunk_id"] for h in kept[name]])
        want = by_v[name.split()[0]]
        assert kept[name][0]["chunk_id"] == want, (name, kept[name][0]["chunk_id"], want)
        assert [v["chunk_id"] for v in kept[name][0]["versions"]] == [by_v[v] for v in ("13", "15", "17")]
    collapse_case = (by_v, sum(i in top for i in members))
    break
assert collapse_case, "no text in three versions is in its own fused top list and top k"

# the system filter: each mask is exactly that system plus "both"
systems = np.array([c["system"] for c in chunks])
for s in ("postgresql", "sqlite"):
    assert np.array_equal(r.allowed[s], np.isin(systems, (s, "both"))), s
both_idx = [i for i, c in enumerate(chunks) if c["system"] == "both"]
assert both_idx, "no chunk is tagged both"

# the filter never returns the other system
wrong = checked = 0
for i in picked[:10]:
    for system in ("postgresql", "sqlite"):
        hits = r.search(self_query(chunks[i]), k=SELF_K, system=system)
        assert len(hits) == SELF_K, (system, chunks[i]["chunk_id"], len(hits))
        assert_collapsed(hits, (system, chunks[i]["chunk_id"]))
        wrong += sum(h["system"] not in (system, "both") for h in hits)
        checked += len(hits)
assert wrong == 0, f"{wrong} results of the wrong system"

# the filter is applied before the top-50 cut: under a filter each first-stage list is the top 50
# of the allowed chunks, computed here independently from the BM25 scores and the cosines
pool_checked = 0
sparse = []   # (query, system, allowed chunks in the unfiltered first-stage lists)
for _, q in samples:
    tokens = hr.tokenize(q)
    bm25_scores = r.bm25.get_scores(tokens)
    qv = r.embedder.encode([hr.QUERY_INSTRUCTION + q], normalize_embeddings=True, convert_to_numpy=True,
                           show_progress_bar=False)[0].astype(np.float32)
    sims = emb @ qv
    unfiltered = set(r._bm25(q, r.allowed[None])) | set(r._dense(q, r.allowed[None]))
    for s in ("postgresql", "sqlite"):
        allowed = r.allowed[s]
        got_bm25, got_dense = r._bm25(q, allowed), r._dense(q, allowed)
        want_bm25 = sorted((i for i in np.flatnonzero(allowed) if set(tokens) & r.token_sets[i]),
                           key=lambda i: (-bm25_scores[i], i))[:hr.FIRST_STAGE_K]
        want_dense = sorted(np.flatnonzero(allowed), key=lambda i: (-sims[i], i))[:hr.FIRST_STAGE_K]
        assert got_bm25 == [int(i) for i in want_bm25], (q, s, "bm25")
        assert got_dense == [int(i) for i in want_dense], (q, s, "dense")
        assert len(got_bm25) == len(got_dense) == hr.FIRST_STAGE_K, (q, s)
        pool_checked += 2
        n_allowed = sum(bool(allowed[i]) for i in unfiltered)
        if n_allowed < SELF_K:
            sparse.append((q, s, n_allowed))
# a filter after the cut would leave these queries with fewer than SELF_K hits
assert sparse, "no sample query has fewer than SELF_K chunks of the other system in its unfiltered top 50"
for q, s, n_allowed in sparse:
    hits = r.search(q, k=SELF_K, system=s)
    assert len(hits) == SELF_K and all(h["system"] in (s, "both") for h in hits), (q, s, len(hits))

# "both" chunks are kept under either filter: each is found by its own query under each system
both_found = 0
for i in both_idx:
    for s in ("postgresql", "sqlite"):
        hits = r.search(self_query(chunks[i]), k=SELF_K, system=s)
        assert chunks[i]["chunk_id"] in [h["chunk_id"] for h in hits], (chunks[i]["chunk_id"], s)
        both_found += 1

# the version filter (Norah, PR #44): version= keeps the PostgreSQL doc and code chunks of that version
# only, before the top-50 cut like the system filter; Stack Exchange answers (no version) and SQLite
# chunks stay unless the system filter removes them. The allowed chunks are computed here on their own.
pg_versioned = np.array([c["system"] == "postgresql" and c["version"] is not None for c in chunks])
chunk_version = np.array([c["version"] or "" for c in chunks])


def want_mask(system, v):
    m = np.ones(len(chunks), bool) if system is None else np.isin(systems, (system, "both"))
    return m if v is None else m & ~(pg_versioned & (chunk_version != v))


def want_lists(q, allowed, n):
    """BM25 and dense top n of the allowed chunks, from the raw scores (not from the retriever's lists)."""
    tokens = set(hr.tokenize(q))
    scores = r.bm25.get_scores(hr.tokenize(q))
    qv = r.embedder.encode([hr.QUERY_INSTRUCTION + q], normalize_embeddings=True, convert_to_numpy=True,
                           show_progress_bar=False)[0].astype(np.float32)
    sims = emb @ qv
    b = sorted((i for i in np.flatnonzero(allowed) if tokens & r.token_sets[i]), key=lambda i: (-scores[i], i))[:n]
    d = sorted(np.flatnonzero(allowed), key=lambda i: (-sims[i], i))[:n]
    return [int(i) for i in b], [int(i) for i in d]


id_index = {c["chunk_id"]: i for i, c in enumerate(chunks)}


def best_rank(lst, h):
    """The best 1-based rank in lst of any version of the hit's text (as search() reports it)."""
    pos = {i: n for n, i in enumerate(lst, 1)}
    found = [pos[id_index[v["chunk_id"]]] for v in h["versions"] if id_index[v["chunk_id"]] in pos]
    if not h["versions"]:
        found = [pos[id_index[h["chunk_id"]]]] if id_index[h["chunk_id"]] in pos else []
    return min(found) if found else None


VERSION_COMBOS = [(None, "13"), (None, "17"), ("postgresql", "15")]
vf = collections.Counter()   # what the version-filtered searches returned
vf_pools = 0
for _, q in samples:
    for s, v in VERSION_COMBOS:
        hits = r.search(q, k=SELF_K, system=s, version=v)
        n = r.last_timings["first_stage_k"]
        assert len(hits) == SELF_K, (q, s, v, len(hits))
        assert_collapsed(hits, (q, s, v))   # `versions` still lists every version of the text
        assert r.last_timings["collapsed"] == 0, (q, s, v, r.last_timings)   # one version left: nothing to collapse
        want_bm25, want_dense = want_lists(q, want_mask(s, v), n)
        for h in hits:
            i = id_index[h["chunk_id"]]
            assert want_mask(s, v)[i], f"{(q, s, v)}: {h['chunk_id']} is not allowed by system={s} version={v}"
            # the hit came from the filtered first-stage lists: its ranks are its ranks in those lists
            assert (h["bm25_rank"], h["dense_rank"]) == (best_rank(want_bm25, h), best_rank(want_dense, h)), \
                (q, s, v, h["chunk_id"], h["bm25_rank"], h["dense_rank"])
            vf["pg doc/code, other version"] += bool(pg_versioned[i] and h["version"] != v)
            vf["pg doc/code, this version"] += bool(pg_versioned[i] and h["version"] == v)
            vf["stack exchange"] += h["source_type"] == "stackexchange"
            vf["sqlite"] += h["system"] == "sqlite"
            vf["wrong system"] += s is not None and h["system"] not in (s, "both")
            vf["hits"] += 1
        # the retriever's mask is exactly the allowed chunks, and its first-stage lists are their top n
        allowed = r.allowed_mask(s, v)
        assert np.array_equal(allowed, want_mask(s, v)), (s, v)
        assert (r._bm25(q, allowed, n), r._dense(q, allowed, n)) == (want_bm25, want_dense), (q, s, v)
        vf_pools += 2
assert vf["pg doc/code, other version"] == 0 and vf["wrong system"] == 0, vf
assert vf["stack exchange"] > 0, f"no Stack Exchange hit under a version filter: {vf}"
assert vf["sqlite"] > 0, f"no SQLite hit under a version filter without a system filter: {vf}"
assert vf["pg doc/code, this version"] > 0, vf
# an int works like the string; version with system="sqlite" changes nothing (no SQLite chunk has a
# PostgreSQL version), and an unknown version is still refused there
assert ranked(r.search(q0, version=17)) == ranked(r.search(q0, version="17"))
sqlite_same = 0
for system, q in samples:
    if system == "sqlite":
        assert ranked(r.search(q, k=SELF_K, system="sqlite", version="13")) == \
            ranked(r.search(q, k=SELF_K, system="sqlite")), q
        sqlite_same += 1
for v in ("13", "15", "17"):
    assert np.array_equal(r.allowed_mask("sqlite", v), r.allowed["sqlite"]), v
try:
    r.search(q0, system="sqlite", version="16")
    raise AssertionError("version '16' accepted with system='sqlite'")
except ValueError:
    pass
# no version passed: the masks are the system masks, unchanged
for s in (None, "postgresql", "sqlite"):
    assert r.allowed_mask(s, None) is r.allowed[s], s

# a version named in the query is a preference, not a filter: a text only in 17, found by its own query
# with "In PostgreSQL 13:" in front, still comes back without version=; with version="13" it does not
only17 = [i for i, c in enumerate(chunks) if pg_versioned[i] and c["source_type"] == "doc"
          and [x["version"] for x in expected_versions[c["chunk_id"]]] == ["17"]]
named_case = None
for i in only17[:20]:
    q = f"In PostgreSQL 13: {self_query(chunks[i])}"
    hits = r.search(q, k=SELF_K)
    if chunks[i]["chunk_id"] not in [h["chunk_id"] for h in hits]:
        continue   # not in its own top k: try the next chunk
    assert r.last_timings["version"] == "13", r.last_timings
    filtered = r.search(q, k=SELF_K, version="13")
    assert len(filtered) == SELF_K, len(filtered)
    assert not [h["chunk_id"] for h in filtered if pg_versioned[id_index[h["chunk_id"]]] and h["version"] != "13"], \
        [h["chunk_id"] for h in filtered]
    named_case = (chunks[i]["chunk_id"], sum(h["version"] == "17" for h in hits))
    break
assert named_case, "no 17-only text found by its own query naming PostgreSQL 13"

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

print("index", rel(INDEX), "rows", emb.shape[0], "dim", emb.shape[1], "norm min/max", f"{norms.min():.6f}/{norms.max():.6f}",
      "; bytes", len(emb_bytes) + (INDEX / "meta.json").stat().st_size)
print("embed model", meta["embed_model"], meta["embed_revision"], "built in", meta["build_seconds"], "s")
print("embeddings_sha256", meta["embeddings_sha256"], "; format_sha256", meta["format_sha256"])
print("rerankers pinned", hr.RERANKERS, "in use", r.reranker_name)
print(f"model snapshots in the local cache ({snapshot_s:.1f} s):", snapshots)
print("versions = requirements.txt pins = meta.json:", {lib: meta["versions"][lib] for lib in LIBS},
      "python", meta["versions"]["python"])
print("held-out answers indexed 0 of", len(held), "; indexed answers", len(se_answers), "= stackexchange_ids.csv")
print("sample queries", len(samples), dict(collections.Counter(s for s, _ in samples)),
      f"; none shares {NGRAM} words with a Stack Exchange title")
print(f"stale index refused in {len(refusals)} of {len(refusals)} cases (unchanged copy loads):")
for case, err in refusals.items():
    print(f"  {case}: {err}")
print(f"self-retrieval {found}/{SELF_N} = {rate:.0%} in top {SELF_K} (min {SELF_MIN:.0%}; {found_as_twin} found as "
      f"another version listing it in `versions`); misses {misses}; "
      f"dense alone {dense_found}/{SELF_N} (min {DENSE_SELF_MIN:.0%}), BM25 alone {bm25_found}/{SELF_N} "
      "(a wiring test, not a quality measure)")
print(f"PostgreSQL versions collapsed: {twin_chunks} chunks share their page and text with another version "
      f"({len(twin_groups)} texts); {len(VERSION_CASES)} query_version cases; a text in 13/15/17 in the fused "
      f"top {hr.RERANK_TOP} comes back once: no version -> {collapse_case[0]['17']}, 'PostgreSQL 13' -> "
      f"{collapse_case[0]['13']}, version=15 -> {collapse_case[0]['15']}; {collapsed_checked} hits checked for "
      "one text per hit and a full `versions` list")
print(f'search: system "" = None, unknown systems and k < 1 raise ValueError, default reranks {hr.RERANK_TOP}, '
      f"k -> reranked {big_k}, all return k hits")
print("system filter: 0 wrong-system results in", checked, "hits checked;", pool_checked,
      f"filtered first-stage lists equal the top {hr.FIRST_STAGE_K} of the allowed chunks;",
      f"{len(sparse)} query/filter pairs with < {SELF_K} allowed chunks unfiltered still get {SELF_K}:",
      [(s, n) for _, s, n in sparse], f'; {len(both_idx)} "both" chunks found under each filter ({both_found} searches)')
print(f"version filter: {vf['hits']} hits in {len(samples) * len(VERSION_COMBOS)} searches {VERSION_COMBOS}, "
      f"0 PostgreSQL doc/code hits of another version, 0 of another system, {vf['pg doc/code, this version']} of the "
      f"version, {vf['stack exchange']} Stack Exchange, {vf['sqlite']} SQLite; k hits each, nothing collapsed; "
      f"{vf_pools} filtered first-stage lists equal the top n of the allowed chunks and every hit's ranks match them; "
      f"version=17 = version='17'; system='sqlite' with a version = without it ({sqlite_same} queries); "
      f"query naming PostgreSQL 13 without version= still returns 17-only {named_case[0]} "
      f"({named_case[1]} hits of 17), with version='13' none of another version")
print(f"load_index {load_index_s:.2f} s; retriever load {load_s:.1f} s; "
      f"search median {sorted(times)[len(times) // 2]:.2f} s, max {max(times):.2f} s")
print(f"re-embedded {len(redo)} chunks ({REEMBED_LONG} longest + {REEMBED_N - REEMBED_LONG} random) in {reembed_s:.0f} s: "
      f"max abs diff {reembed_diff:.2e} (max {REEMBED_TOL:.0e}), min cosine {reembed_cos:.7f}")
print("BM25 rebuilt: idf, doc lengths and scores for the", len(samples), "sample queries identical")
print("check_index passed")
