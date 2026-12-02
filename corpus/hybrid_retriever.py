# CS6120 - NLP - Fall 2026
# Instructor: Karl Ni
# Nguyen Ha - 002591929
"""A5: hybrid retriever over the A4 chunks (BM25 + bge-base-en-v1.5 + cross-encoder reranker).

search(query, k, system, version) runs:
  1. the filters, applied before any cut: system (None or "" for all, "postgresql" or "sqlite";
     chunks tagged "both" match either) and version (None or "" for all, else 13, 15 or 17:
     PostgreSQL doc and code chunks of other versions are left out; Stack Exchange answers carry
     no version and SQLite chunks are not PostgreSQL, so both stay unless system= removes them),
  2. BM25 top max(50, k) (same tokenizer and passage text as app/retrieval.py) and dense top
     max(50, k) (bge-base-en-v1.5 with its query instruction, cosine against data/index/embeddings.npy),
  3. reciprocal rank fusion (k = 60) of the two lists,
  4. the version collapse: PostgreSQL doc and code chunks of the same page or file with the
     same text in 13, 15 and 17 become one candidate, the version the query names
     (query_version(query), a preference only) or else the newest that has the text (with
     version= only that version is left, so nothing is collapsed); if fewer than max(30, k)
     candidates are left, both first-stage lists are doubled and steps 2-4 repeat,
  5. a cross-encoder rerank of the top max(30, k) candidates, and returns the top k.
It returns k hits whenever the filter allows at least k distinct texts, never fewer because of
the query: there is no score threshold, so an off-topic query still gets k hits (see search()).
Each hit is the chunk dict plus `retrieval_score` (reranker score, a logit), `bm25_rank` and
`dense_rank` (1-based rank in each first-stage list after the filter, None if not in it; for a
collapsed text, the best rank of any of its versions), and `versions`: every version that has this
exact text on this page or in this file, as [{"version", "chunk_id"}] from oldest to newest, so a
citation can name them all (one entry for a text found in one version, [] for Stack Exchange).

Model revisions are pinned so a rebuild and every query use the same weights. The
reranker is chosen with the RERANK_MODEL environment variable (one of RERANKERS, or
"none" to return the fused order). The index must match the chunks file and this code:
load_index raises StaleIndexError if chunks.jsonl, the embedding revision, embeddings.npy
(embeddings_sha256), the passage text or the query instruction (format_sha256) differ from
the build, or if meta.json predates one of these fields.

This module imports numpy and rank_bm25; load_embedder and load_reranker also import
sentence-transformers and torch. It does not need the corpus helpers, so the app can import it.
"""
import hashlib
import io
import json
import operator
import os
import re
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
EMBED_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
EMBED_DIM = 768
MAX_SEQ_LENGTH = 512
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
RERANKERS = {   # model id -> pinned Hugging Face commit
    "BAAI/bge-reranker-base": "2cfc18c9415c912f9d8155881c133215df768a70",
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
}
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FIRST_STAGE_K = 50
RRF_K = 60
RERANK_TOP = 30

TOKEN = re.compile(r"[a-z0-9_]+")
# A version named with the product: "PostgreSQL 13", "Postgres v15", "PG17", "pg 13", "postgresql
# version 13", "postgresql-13.4". Not inside another name ("node-postgres v13", "pg_dump 13"). A bare
# "version 15" or "v13" does not count: it is often a client's or another product's version
# ("Npgsql version 15", "version 13 of pgbouncer"); a caller that knows the version passes version=.
VERSION_PG = re.compile(r"(?<![\w-])(?:postgres(?:ql)?|pg)\s*-?\s*(?:version\s*|v)?(\d+)(?:\.\d+)*\b", re.I)


class StaleIndexError(RuntimeError):
    """The index in data/index/ was not built from this chunks file with these models."""


def tokenize(text):
    return TOKEN.findall(text.lower())


def passage_text(chunk):
    # Same as index_text in app/retrieval.py: the text alone often does not name its page or function.
    head = [chunk.get("title") or "", chunk.get("section") or "", " ".join(chunk.get("symbols") or [])]
    return " ".join(head) + " " + chunk["text"]


def version_key(v):
    return tuple(int(x) for x in v.split("."))


def query_version(query, versions):
    """The first PostgreSQL major version in `versions` that the query names with the product
    (VERSION_PG), or None."""
    for m in VERSION_PG.finditer(query):
        if m[1] in versions:
            return m[1]
    return None


def twin_key(chunk):
    """Chunks with the same key hold the same text on the same page or file in another version:
    PostgreSQL docs and code only (Stack Exchange answers have no version, SQLite has one)."""
    if chunk["system"] != "postgresql" or chunk["version"] is None:
        return None
    page = chunk["path"].replace(f"/{chunk['system']}/{chunk['version']}/", "/", 1)
    return chunk["source_type"], page, chunk["text"]


def format_sha256(chunks):
    """sha256 of what the index was built from besides the weights: every passage as embedded
    (passage_text, in chunk order) and the query instruction used against those passages.

    A change to passage_text or QUERY_INSTRUCTION changes it; an edit to comments does not.
    """
    h = hashlib.sha256(json.dumps({"query_instruction": QUERY_INSTRUCTION}).encode("utf-8"))
    for c in chunks:
        h.update(b"\0" + passage_text(c).encode("utf-8"))
    return h.hexdigest()


def ids_sha256(ids):
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def read_chunks(path):
    """(chunks, sha256 of the file). Split on newlines only, like reading the file line by line."""
    raw = Path(path).read_bytes()
    return [json.loads(line) for line in raw.decode("utf-8").split("\n") if line], hashlib.sha256(raw).hexdigest()


def load_index(chunks_path, index_dir):
    """(chunks, embeddings, meta), or StaleIndexError if the index does not belong to the chunks
    or was built with another embedding revision, passage text or query instruction."""
    index_dir = Path(index_dir)
    for p in (index_dir / "meta.json", index_dir / "embeddings.npy"):
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing: build it with corpus/build_index.py")
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    chunks, sha = read_chunks(chunks_path)
    problems = []
    if meta.get("chunks_sha256") != sha:
        problems.append(f"chunks file sha256 {sha[:12]} != {str(meta.get('chunks_sha256'))[:12]} in meta")
    if meta.get("chunk_count") != len(chunks):
        problems.append(f"{len(chunks)} chunks != {meta.get('chunk_count')} in meta")
    if meta.get("chunk_ids_sha256") != ids_sha256([c["chunk_id"] for c in chunks]):
        problems.append("chunk ids or their order differ from meta")
    if (meta.get("embed_model"), meta.get("embed_revision")) != (EMBED_MODEL, EMBED_REVISION):
        problems.append(f"index built with {meta.get('embed_model')}@{meta.get('embed_revision')}, "
                        f"retriever uses {EMBED_MODEL}@{EMBED_REVISION}")
    if (meta.get("max_seq_length"), meta.get("normalized")) != (MAX_SEQ_LENGTH, True):
        problems.append(f"index built with max_seq_length {meta.get('max_seq_length')}, normalized "
                        f"{meta.get('normalized')}; retriever uses {MAX_SEQ_LENGTH}, True")
    for key in ("embeddings_sha256", "format_sha256"):
        if key not in meta:
            problems.append(f"meta.json has no {key} (written by an older build_index.py)")
    # only blame the code when the chunks themselves match the build
    if "format_sha256" in meta and meta.get("chunks_sha256") == sha and meta["format_sha256"] != format_sha256(chunks):
        what = "query instruction" if meta.get("query_instruction", QUERY_INSTRUCTION) != QUERY_INSTRUCTION \
            else "passage text or query instruction"
        problems.append(f"{what} differs from the build (format_sha256)")
    data = (index_dir / "embeddings.npy").read_bytes()
    if "embeddings_sha256" in meta and meta["embeddings_sha256"] != hashlib.sha256(data).hexdigest():
        problems.append("embeddings.npy differs from the file the build wrote (embeddings_sha256)")
    if problems:
        raise StaleIndexError("stale index, rebuild with corpus/build_index.py: " + "; ".join(problems))
    emb = np.load(io.BytesIO(data))
    if emb.shape != (len(chunks), EMBED_DIM) or emb.dtype != np.float32:
        raise StaleIndexError(f"embeddings {emb.shape} {emb.dtype}, expected ({len(chunks)}, {EMBED_DIM}) float32")
    return chunks, emb, meta


def load_embedder():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION, device="cpu")
    m.max_seq_length = MAX_SEQ_LENGTH
    return m


def load_reranker(name):
    if name == "none":
        return None
    if name not in RERANKERS:
        raise ValueError(f"reranker {name!r} has no pinned revision; use one of {sorted(RERANKERS)} or 'none'")
    import torch
    from sentence_transformers import CrossEncoder
    # Identity keeps the raw logit: a sigmoid can saturate at 1.0 and tie the best hits.
    return CrossEncoder(name, revision=RERANKERS[name], device="cpu", max_length=MAX_SEQ_LENGTH,
                        activation_fn=torch.nn.Identity())


class HybridRetriever:
    def __init__(self, chunks, embeddings, reranker=None):
        self.chunks = chunks
        self.embeddings = embeddings
        tokens = [tokenize(passage_text(c)) for c in chunks]
        self.token_sets = [set(t) for t in tokens]
        self.bm25 = BM25Okapi(tokens)
        systems = np.array([c["system"] for c in chunks])
        self.allowed = {None: np.ones(len(chunks), bool)}
        for s in ("postgresql", "sqlite"):
            self.allowed[s] = (systems == s) | (systems == "both")
        # the version filter removes PostgreSQL docs and code of the other versions, and nothing else
        pg_versioned = np.array([twin_key(c) is not None for c in chunks])
        chunk_versions = np.array([c["version"] or "" for c in chunks])
        self.pg_versions = sorted({c["version"] for c in chunks if twin_key(c) is not None}, key=version_key)
        self._version_ok = {v: ~(pg_versioned & (chunk_versions != v)) for v in self.pg_versions}
        self._masks = {}
        # version twins: group[i] lists the chunks with chunk i's text, oldest version first
        by_key = {}
        for i, c in enumerate(chunks):
            key = twin_key(c)
            if key is not None:
                by_key.setdefault(key, []).append(i)
        self.group = {}
        for members in by_key.values():
            members.sort(key=lambda i: version_key(chunks[i]["version"]))
            for i in members:
                self.group[i] = members
        self._query_cache = {}
        self.embedder = load_embedder()
        self.reranker_name = reranker or os.environ.get("RERANK_MODEL") or DEFAULT_RERANKER
        self.reranker = load_reranker(self.reranker_name)
        self.last_timings = {}

    @classmethod
    def from_files(cls, chunks_path, index_dir, reranker=None):
        chunks, emb, _ = load_index(chunks_path, index_dir)
        return cls(chunks, emb, reranker)

    @classmethod
    def from_file(cls, chunks_path, index_dir=None, reranker=None):
        """Drop-in for BM25Retriever.from_file: the index defaults to data/index/ next to data/chunks/."""
        chunks_path = Path(chunks_path)
        return cls.from_files(chunks_path, index_dir or chunks_path.parent.parent / "index", reranker)

    @classmethod
    def from_dir(cls, index_dir, chunks_path=None, reranker=None):
        index_dir = Path(index_dir)
        return cls.from_files(chunks_path or index_dir.parent / "chunks" / "chunks.jsonl", index_dir, reranker)

    def _cached(self, kind, query, compute):
        # one entry per kind: a search that widens its first stage scores the query only once
        hit = self._query_cache.get(kind)
        if hit is None or hit[0] != query:
            hit = self._query_cache[kind] = (query, compute())
        return hit[1]

    def _bm25(self, query, allowed, n=FIRST_STAGE_K):
        q = tokenize(query)
        if not q:
            return []
        scores = self._cached("bm25", query, lambda: self.bm25.get_scores(q))
        q = set(q)
        out = []
        for i in np.argsort(-scores, kind="stable"):
            # BM25 idf can be <= 0 for very common words, so require a shared word (as app/retrieval.py does).
            if allowed[i] and q & self.token_sets[i]:
                out.append(int(i))
                if len(out) == n:
                    break
        return out

    def _dense(self, query, allowed, n=FIRST_STAGE_K):
        q = self._cached("dense", query, lambda: self.embedder.encode(
            [QUERY_INSTRUCTION + query], normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False)[0].astype(np.float32))
        sims = np.where(allowed, self.embeddings @ q, -np.inf)
        return [int(i) for i in np.argsort(-sims, kind="stable")[:n] if allowed[i]]

    def allowed_mask(self, system, version):
        """The chunks search() ranks: those of `system` (None, "postgresql" or "sqlite") that pass
        the version filter (None, or one of pg_versions). Both arguments must already be checked.

        A version removes the PostgreSQL doc and code chunks of every other version and nothing
        else: Stack Exchange answers have no version, and SQLite chunks are not PostgreSQL, so with
        system="sqlite" a version changes nothing."""
        if version is None:
            return self.allowed[system]
        if (system, version) not in self._masks:
            self._masks[system, version] = self.allowed[system] & self._version_ok[version]
        return self._masks[system, version]

    def _keep(self, members, version):
        """The version of a text to return: the asked one if it has the text, else the newest."""
        for i in members:
            if self.chunks[i]["version"] == version:
                return i
        return members[-1]

    def versions(self, i):
        if i in self.group:
            return [{"version": self.chunks[j]["version"], "chunk_id": self.chunks[j]["chunk_id"]}
                    for j in self.group[i]]
        c = self.chunks[i]
        return [] if c["version"] is None else [{"version": c["version"], "chunk_id": c["chunk_id"]}]

    def search(self, query, k=6, system=None, version=None):
        """Top-k chunks for the query as dicts with `retrieval_score`, `bm25_rank`, `dense_rank`
        and `versions`.

        system: None (or "", as in app/retrieval.py) for all chunks, "postgresql" or "sqlite".
        Chunks tagged "both" match either. Any other value raises ValueError, as does k < 1.

        version: a filter on the PostgreSQL version, "13", "15", "17" or the int (None or "" for
        none; another value raises ValueError, also with system="sqlite"). It filters PostgreSQL
        docs and code: chunks of the other versions are left out before the first-stage cut, like
        the system filter, so only that version's copy of a text can come back. Stack Exchange
        answers carry no version and stay, and so do SQLite chunks unless system= removes them;
        with system="sqlite" it therefore changes nothing. It combines with system=.
        A version named in the query text (query_version, e.g. "In PostgreSQL 13, ...") is not a
        filter: without version= it only picks which copy of a text shared across versions comes
        back, and chunks of other versions still come back. Without either, a shared text comes
        back as its newest copy. An evaluation whose items carry a version should pass
        version=item.version. With or without it, `versions` lists every copy of the text
        (chunk_id per version) so a scorer can accept any of them.

        Always returns k hits (fewer only if the filter allows fewer than k distinct texts): there is no
        relevance cut-off, so an off-topic query also gets k hits. `retrieval_score` is the raw
        reranker logit (no sigmoid), a score of the (query, chunk) pair that is not normalized
        within the query, so a caller can use it as an off-topic signal: e.g. treat a top hit
        below a threshold tuned on labelled questions as "no answer in the corpus". This module
        sets no threshold. It depends on the reranker (RERANK_MODEL); with RERANK_MODEL=none the
        score is the fused RRF score, which is rank-based and useless for this.
        """
        if system == "":
            system = None
        if system not in self.allowed:
            raise ValueError(f"system must be None, '', 'postgresql' or 'sqlite', not {system!r}")
        k = operator.index(k)
        if k < 1:
            raise ValueError(f"k must be at least 1, not {k}")
        if version == "":
            version = None
        if version is not None:
            version = str(version)
            if version not in self.pg_versions:
                raise ValueError(f"version must be None, '' or one of {self.pg_versions}, not {version!r}")
        version_filter = version
        version = version_filter or query_version(query, self.pg_versions)   # the copy to keep
        allowed = self.allowed_mask(system, version_filter)
        first_k, rerank_n = max(FIRST_STAGE_K, k), max(RERANK_TOP, k)
        self._query_cache.clear()
        t0 = time.perf_counter()
        t_bm25 = t_dense = 0.0
        while True:
            t = time.perf_counter()
            bm25 = self._bm25(query, allowed, first_k)
            t_bm25 += time.perf_counter() - t
            t = time.perf_counter()
            dense = self._dense(query, allowed, first_k)
            t_dense += time.perf_counter() - t
            fused = {}
            for ranked in (bm25, dense):
                for rank, i in enumerate(ranked, 1):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
            # one candidate per text: it takes the place of the first of its versions in the fused order
            candidates, seen = [], set()
            for i in sorted(fused, key=lambda i: (-fused[i], i)):
                members = self.group.get(i, [i])
                if members[0] in seen:
                    continue
                seen.add(members[0])
                candidates.append((self._keep(members, version), members, fused[i]))
            if len(candidates) >= rerank_n or (len(bm25) < first_k and len(dense) < first_k):
                break
            first_k *= 2   # the collapse left too few candidates: widen both first-stage lists
        top = [i for i, _, _ in candidates[:rerank_n]]
        t2 = time.perf_counter()
        if self.reranker is not None and top:
            scores = self.reranker.predict([(query, passage_text(self.chunks[i])) for i in top],
                                           batch_size=min(rerank_n, 32), show_progress_bar=False)
            scores = [float(s) for s in np.asarray(scores).reshape(-1)]
        else:
            scores = [score for _, _, score in candidates[:rerank_n]]   # the best fused score of the text
        t3 = time.perf_counter()
        order = sorted(range(len(top)), key=lambda j: (-scores[j], j))[:k]   # ties keep the fused order
        bm25_rank = {i: r for r, i in enumerate(bm25, 1)}
        dense_rank = {i: r for r, i in enumerate(dense, 1)}

        def best(ranks, members):
            found = [ranks[i] for i in members if i in ranks]
            return min(found) if found else None

        self.last_timings = {"bm25_s": t_bm25, "dense_s": t_dense, "rerank_s": t3 - t2, "total_s": t3 - t0,
                             "reranked": len(top) if self.reranker is not None else 0, "first_stage_k": first_k,
                             "collapsed": len(fused) - len(candidates), "version": version,
                             "version_filter": version_filter}
        return [{**self.chunks[top[j]], "retrieval_score": scores[j],
                 "bm25_rank": best(bm25_rank, candidates[j][1]), "dense_rank": best(dense_rank, candidates[j][1]),
                 "versions": self.versions(top[j])} for j in order]
