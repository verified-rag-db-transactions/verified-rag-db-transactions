# Corpus (tasks A1-A6)

Raw sources for the transactions assistant. Scripts and source lists live here. The downloaded files are committed in `data/raw/` as one frozen snapshot, so the index and evals all use the same copy. It holds only the source files and their `_ingest_log.csv` files; run state (the Stack Exchange API cache and `_progress.json`) is gitignored, and `code_manifest.csv` records the commit and sha256 of every code file. Doc pages are fetched live and Stack Exchange answers can be edited, so a rebuild may not match it. Licenses for the data are in `data/LICENSE`.

## Rebuild

Only needed to refresh the snapshot. A fresh clone already has the data.

```
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt
.venv/Scripts/python corpus/fetch_docs.py            # A1: doc pages
.venv/Scripts/python corpus/fetch_source.py          # A2: pinned source + tests, writes code_manifest.csv
.venv/Scripts/python corpus/check_raw.py
.venv/Scripts/python corpus/fetch_stackexchange.py run 10   # A3: Stack Exchange answers
.venv/Scripts/python corpus/check_stackexchange.py
```

Existing files are skipped (`--force` refetches). Stack Exchange responses are cached in `data/raw/stackexchange/api_cache/` (gitignored), so a rerun only spends API quota on new requests (300 per day without a key). `check_raw.py` checks that every source in `sources.csv` has its file or a logged failure, that every doc page matches the size and sha256 of its latest ingest log row, that every code file matches `code_manifest.csv`, and that `data/raw/docs/` and `data/raw/code/` hold no file other than the sources in `sources.csv` and their two `_ingest_log.csv` files.

## Chunks (A4)

```
.venv/Scripts/python corpus/build_chunks.py       # writes data/chunks/chunks.jsonl (gitignored, about 5 s)
.venv/Scripts/python corpus/check_chunks.py
```

`build_chunks.py` splits `data/raw/` into 10,559 chunks of at most 1,500 characters. With the bge-base-en-v1.5 tokenizer, a passage as embedded (title, section, symbols and text) has a median of 271 tokens, p90 429 and p99 554; 238 of the 10,559 passages (2.3%, 212 of them code, mostly SQLite source and tests) are longer than the 512-token limit of the embedder and the reranker, which therefore see only their first 512 tokens. BM25 indexes the full text, and the app and the verifier pass the full chunk text to the LLM. The output is the same on every run, so chunk ids are stable across runs; re-splitting a section renumbers its later chunks, so compare chunks by URL across corpus versions.

- Docs (2,091): split by section. PostgreSQL sections come from `<div class="sect2" id=...>`, SQLite sections from headings and the per-PRAGMA markers. `url` links to the section anchor. The "See Also" section of a PostgreSQL reference page (38 on 38 pages, such as `sql-begin.html`) is skipped: it is a bare list of links, such as `COMMIT, ROLLBACK, START TRANSACTION, SAVEPOINT`, which as a chunk under 80 characters matches a query by command names alone. `build_chunks.py` fails if one ever holds more than its heading and links, so no prose is dropped. Skipping them removed 35 chunks from the 10,479-chunk build; the 38 doc chunks still under 80 characters are short prose (a one-line example such as `BEGIN;`, a parameter or compatibility sentence, a page synopsis, an unused SQLite result code, the psql `\copyright` entry). A definition-list entry (its `<dt>` term, such as `SHARE (ShareLock)` in `explicit-locking.html` or a VACUUM option in `sql-vacuum.html`, and its `<dd>` description) stays in one chunk when it fits in 1,500 characters. A longer entry gets chunks of its own, and every chunk after its first starts with the term line again (for an entry in a nested list, the outer term first), so every chunk that holds part of a description names what it describes. Before the first term rule, 107 doc chunks ended with a term whose description started the next chunk; with a rule that kept only the first block of a description with its term, 141 doc chunks still started in the middle of a description without its term (such as `Acquired by CREATE INDEX` right before the next lock mode). With the current rule both are 0: compared with that build, 315 doc chunks changed and 70 were added (entries that no longer share chunks, mostly the option lists of `app-psql.html`, `runtime-config-client.html` and `runtime-config-wal.html`), 75 term lines are repeated, and apart from them the paragraphs of every section are the same, in the same order.
- Code (4,818): C files split by top-level function, together with the comment above it. Test files are split by test group, and READMEs by heading. Long functions are cut at blank lines into about equal parts. `url` is a GitHub permalink to the exact lines at the pinned commit.
- Stack Exchange (3,650): the 2,925 answers in `stackexchange_ids.csv`, split by paragraph when long. Answers not in that list are not indexed. Each chunk keeps its author, license and question id.

No chunk crosses a section, function or answer. `check_chunks.py` checks that every code chunk matches its lines in the raw file, that every non-blank code line and every manifest function is in a chunk, that every doc anchor exists in its page, that no doc chunk contains a diagram-only label run (3 consecutive `<svg>` label words that occur nowhere else in the page) or a show/hide toggle line (`name: show` or `name: hide`), that every PostgreSQL See Also section is link-only and in no chunk (no section path ending in "See Also", no paragraph equal to its link list), that no doc chunk ends with a `<dt>` term (rendered as the chunker renders it) whose description starts the next chunk of its section (846 terms checked), that no doc chunk starts inside a `<dd>` unless its own term line comes right before (846 descriptions checked), that a chunk of each `sql-vacuum.html` states that VACUUM cannot be executed inside a transaction block, and that the index holds exactly the answers in `stackexchange_ids.csv`.

### Chunk fields

Every chunk has all of these keys. A field that does not apply is null.

| Field | Doc | Code | Stack Exchange |
|---|---|---|---|
| `chunk_id` | `doc:postgresql:17:transaction-iso.html#XACT-SERIALIZABLE:0` | `code:postgresql:17:src/.../xact.c:L2189-L2229` | `se:dba:23945:0` |
| `source_type` | `doc` | `code` | `stackexchange` |
| `system` | `postgresql` or `sqlite` | same | same, or `both` |
| `version` | `13` / `15` / `17` / `3.54.1` | same | null (see `versions_mentioned`) |
| `title` | page title | file path | question title |
| `section` | section path, e.g. `13.2. Transaction Isolation > 13.2.3. Serializable Isolation Level` | README heading | |
| `url` | page URL with `#anchor` | permalink with `#L<a>-L<b>` | answer URL |
| `path` | raw file under `data/raw/` | same | same |
| `anchor` | section anchor | | |
| `line_start`, `line_end` | | lines in the file, 1-based | |
| `symbols` | | functions or test names in the chunk | |
| `tag`, `commit` | | release tag and commit | |
| `site`, `question_id`, `answer_id`, `score`, `is_accepted`, `author`, `author_url`, `created`, `last_edited` | | | from the API |
| `versions_mentioned` | | | versions named in the question title or answer, e.g. `postgresql 9.6` |
| `license` | PostgreSQL License or Public domain | same | CC BY-SA 2.5 / 3.0 / 4.0 |
| `fetched_at` | fetch time of the page | | fetch time of the answer |
| `text` | chunk text; code blocks fenced with ``` | exact source lines | answer text |

For embedding, put `title` and `section` (or `symbols`) before `text`. The text alone often does not name its page or function.

## Index (A5)

```
uv pip install -p .venv torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU wheel, before requirements.txt
.venv/Scripts/python corpus/build_index.py        # writes data/index/ (gitignored)
.venv/Scripts/python corpus/check_index.py
.venv/Scripts/python corpus/sample_retrieval.py [--filter] [--index DIR]   # top 5 for the 12 queries in sample_queries.txt
```

`build_index.py` embeds every chunk (title, section and symbols, then the text) with bge-base-en-v1.5 and writes `data/index/embeddings.npy` (one L2-normalized float32 row of 768 per chunk, in chunk order) and `meta.json` (chunks file sha256, chunk id hash, `embeddings_sha256` of `embeddings.npy`, `format_sha256` of every passage text as embedded plus the query instruction, the query instruction itself, model and revision, the versions of Python and of the ten libraries pinned in `requirements.txt`, build time). `data/index/` is not committed: it is rebuilt from `data/chunks/` (A6 runs the build in Docker). For 10,559 chunks the build took 1,896 s (32 min) on 4 CPU threads with nothing else running (the 10,479-chunk build took 2,412 s), and the index is 32,438,438 bytes: `embeddings.npy` is 32,437,376 bytes (10,559 x 768 x 4 plus a 128-byte header) and `meta.json` 1,062 bytes. `requirements.txt` also pins tokenizers, huggingface_hub, safetensors, scipy and scikit-learn (the last two are required by sentence-transformers).

`hybrid_retriever.py` has `HybridRetriever` with the same `search(query, k=6, system=None)` as the app's `BM25Retriever`, plus an optional PostgreSQL version filter: `search(query, k=6, system=None, version=None)`. `from_file(chunks_path)` loads the index from `data/index/` next to `data/chunks/`. A search:

1. applies the filters before any cut:
   - `system`: `postgresql` or `sqlite`; chunks tagged `both` match either; `None` or `""` means no filter, as in `BM25Retriever`; any other value raises `ValueError`.
   - `version`: 13, 15 or 17 (int or string); `None` or `""` means no filter; any other value raises `ValueError`, also with `system="sqlite"`. It filters PostgreSQL docs and code: chunks of the other two versions are left out. Stack Exchange answers carry no version and stay, and SQLite chunks stay unless `system` removes them, so with `system="sqlite"` a version changes nothing. The two filters combine (`system="postgresql", version=15` keeps PostgreSQL 15 docs and code plus PostgreSQL and `both` answers).
   - A version named in the query text is not a filter (see step 4),
2. takes the BM25 top 50 (same tokenizer and text as `app/retrieval.py`) and the dense top 50 (query prefixed with `Represent this sentence for searching relevant passages: `), or the top k of each if k > 50,
3. fuses the two lists with reciprocal rank fusion (k = 60),
4. collapses PostgreSQL versions: doc and code chunks of the same page or file with the same text in 13, 15 and 17 become one candidate, at the place of the first of them in the fused order. It keeps the version the query names, else the newest version that has the text; with `version=` only that version's copy passed the filter, so there is nothing left to collapse. A version named in the query is a preference only: it picks which copy of a shared text comes back, and chunks of other versions still come back. The query's version is the first 13, 15 or 17 named with the product (`PostgreSQL 13`, `Postgres v15`, `PG17`, `pg 13`, `postgresql version 13`). A bare `version 15` or `v13` never counts, because it is often the version of a client or another product (`Npgsql version 15 with PostgreSQL 13` keeps 13; `node-postgres v13`, `version 13 of pgbouncer` and `tested on version 15 of SQLite` name none); a caller that knows the version passes `version=`, which filters. Other versions such as 9.6 or 16 are ignored. If fewer than 30 (or k) candidates are left, both first-stage lists are doubled and steps 2 to 4 repeat,
5. reranks the top 30 (the top k if k > 30) with a cross-encoder and returns the top k.

Each hit is the chunk plus `retrieval_score` (reranker logit), `bm25_rank` and `dense_rank` (for a collapsed text, the best rank of any of its versions), and `versions`: every version with this exact text on this page or in this file, as `[{"version", "chunk_id"}]` from oldest to newest, so a citation can name them all (one entry for a text in one version only, `[]` for Stack Exchange). With `version=` set, `versions` still lists every version that has the text (the hit is the copy of the filtered version), so a scorer can match a chunk id of any version. In the 10,559-chunk index 3,045 PostgreSQL doc and code chunks (1,205 texts) share their page or file and exact text with another version. Texts that differ by a word are not collapsed: for Q2 (REPEATABLE READ serialization failure) the top 5 holds both the 13 chunk and the 17 chunk of the Repeatable Read section (`transaction-iso.html#XACT-REPEATABLE-READ:1`), because 15 and 17 are identical and list `MERGE` among the commands in one sentence, and 13 does not.

For callers, such as the verifier and the evaluation harness: without a version named in the query or passed as `version=`, a text shared across versions comes back as its newest copy (usually the 17 chunk). The evaluation harness should pass `version=item.version` as a filter for items pinned to PostgreSQL 13, 15 or 17 (and `version=None` for items without one), so every PostgreSQL doc and code hit is of that version, and Stack Exchange answers still compete for the slots. Naming the version in the question text does not filter. Whatever copy is returned, `versions` lists every copy with its `chunk_id`, so a scorer that expects a chunk of another version can accept any of them. `search` always returns k hits, fewer only if the filter allows fewer than k distinct texts: there is no relevance cut-off, so an off-topic query also gets k hits and `HybridRetriever` never returns `[]` (k < 1 raises `ValueError`). The app's `BM25Retriever` returned `[]` only when no word of the query occurs in any chunk. `retrieval_score` can serve as an off-topic signal with a threshold tuned on labelled questions; the retriever sets none.

The retriever refuses an index (`StaleIndexError`, "rebuild with corpus/build_index.py") whose meta does not match the chunks file, the embedding revision or `max_seq_length`, whose `embeddings.npy` differs from `embeddings_sha256`, whose passage text or query instruction differs from `format_sha256`, or whose `meta.json` lacks either hash (an index built before these checks). So rebuild the index after every chunk change and every change to `passage_text` or `QUERY_INSTRUCTION`. The module imports numpy and rank_bm25; `load_embedder` and `load_reranker`, which every `HybridRetriever` calls, also import sentence-transformers and torch.

| Role | Model | Pinned revision |
|---|---|---|
| Embeddings | `BAAI/bge-base-en-v1.5` | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` |
| Reranker (default) | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` |
| Reranker (option) | `BAAI/bge-reranker-base` | `2cfc18c9415c912f9d8155881c133215df768a70` |

`RERANK_MODEL` picks the reranker (`none` returns the fused order). Per-query time on 4 CPU threads over the 12 sample queries without the filter, model already loaded, on the 10,559-chunk index:

| Reranker | Search median | Search max | Rerank median |
|---|---|---|---|
| ms-marco-MiniLM-L-6-v2 | 1.21 s | 1.56 s | 1.11 s |
| bge-reranker-base | 7.27 s | 8.13 s | 7.19 s |

Times vary between runs (MiniLM with `--filter`: median 1.23 s, max 1.41 s; on the 10,489-chunk index MiniLM had a median of 1.09 s and bge-reranker-base 6.74 s; on the 10,479-chunk index over 10 queries MiniLM had 1.41 s and bge-reranker-base medians of 8.05 s to 9.73 s, and one a 21.98 s max). Loading the retriever (chunks, BM25, both models) took 5.4 to 5.7 s with MiniLM and 7.5 s with bge-reranker-base.

MiniLM is the default because it is 5 to 7 times faster, and bge-reranker-base did not give a clearly better top 5 on the sample queries: on the 10,478-chunk index it was better on Q9 (it adds the checkpoint sections of `wal.html`) and worse on Q1 (three copies of the BEGIN page instead of answers about COMMIT in procedures) and Q3 (no SKIP LOCKED answer). On the 10,479-chunk index, Q6 (SQLite upsert with ON CONFLICT DO UPDATE) without the filter puts three `lang_upsert.html` chunks at 1, 2 and 4 with MiniLM, and the PostgreSQL `sql-insert.html` ON CONFLICT section first with bge-reranker-base, then four `lang_upsert.html` chunks. Before the UPSERT page was added, all five Q6 hits were PostgreSQL chunks. Q6 still has two PostgreSQL hits (3 and 5) with MiniLM without the filter; with `--filter` all five are SQLite chunks, and the verifier in #41 passes the detected system as the filter. On the 10,479-chunk index, before the version collapse, Q10 (SAVEPOINT in PostgreSQL vs SQLite) returned only the PostgreSQL `sql-rollback-to` and `sql-savepoint` Compatibility sections, the same section from 13, 15 and 17. Results sha256 on that index: MiniLM `fda42eece43784812b9e2f651a8be26ce2b8491470f9031a6a59f5d168251713`, MiniLM with `--filter` `9df4839f5fb4f1ffdc52297ae9f2cc8d2a44177531bd3ed1bf79f9d61590dc05`, bge-reranker-base `419a17d31186bcd929f0cf4db6839b60089f2f75788b9af920f642e06e1c8b14`.

On the 10,559-chunk index with the collapse (MiniLM, the same top 5 with and without `--filter` except Q6; the same chunk ids as on the 10,489-chunk index, and as on the 10,487-chunk index except Q9, where the `pragma.html` wal_checkpoint chunk that now keeps the RESTART term with its description is 2nd):

- Q10: each Compatibility section comes back once, as the 17 chunk listing 13, 15 and 17 (1 `sql-rollback-to`, 2 `sql-savepoint`), then three PostgreSQL answers (3 dba 262645, 4 stackoverflow 33860302, 5 stackoverflow 20597472). The freed slots went to PostgreSQL answers, not to SQLite: there is still no SQLite chunk in the top 5.
- Q11 (VACUUM inside a transaction block): the `sql-vacuum.html` Notes section that says VACUUM cannot be executed inside a transaction block is 4th (`doc:postgresql:17:sql-vacuum.html#id-1.9.3.184.8:0`, dense rank 2, BM25 rank 39); 1 to 3 and 5 are answers.
- Q12 (what SQLite rolls back when a statement fails in a transaction): 3rd is `lang_transaction.html#response_to_errors_within_a_transaction:0` ("SQLite attempts to undo just the one statement it was working on and leave changes from prior statements ... intact"), 4th the `lang_conflict.html` Notes (SQLITE_TOOBIG may act like ROLLBACK instead of ABORT); 1, 2 and 5 are answers. The ABORT description in `lang_conflict.html#conflict_resolution_algorithms:0` is not in the top 5.
- Q6 without the filter: `lang_upsert.html` at 1, 2 and 4, PostgreSQL at 3 (`sql-insert.html` ON CONFLICT) and 5 (an answer); with `--filter` all five are `lang_upsert.html` chunks.
- The version filter (`version=`, not used by `sample_retrieval.py`): Q10 with `version=17` (or 13) returns the same texts in the same order in its top 5 and top 10 as without it, with the two Compatibility sections as the 17 (or 13) chunk, because the collapse had already given the freed slots to answers; only the first-stage ranks of the hits move up (for example `sql-savepoint` BM25 22 -> 20, dense 31 -> 27), since the other versions no longer compete. Q1 at k = 10 shows the filter: without it the BEGIN page Description comes back twice, the 13 chunk 6th and the 17 chunk (same text in 15 and 17, not in 13) 10th; with `version=17` only the 17 chunk (9th) and with `version=13` only the 13 chunk (6th) is left, and an answer (`se:stackoverflow:49740572:0`) takes the freed slot.

bge-reranker-base on the 10,559-chunk index (without the filter): Q11 puts the VACUUM Notes chunk of 17, 15 and 13 at 1, 2 and 5 (their texts differ, so they are not collapsed); Q12 has `lang_transaction.html#response_to_errors_within_a_transaction:0` 2nd and `rescode.html#abort_rollback:0` 4th; Q10 has the two Compatibility sections, two PostgreSQL answers at 3 and 4, and an SQLite answer at 5 (`se:stackoverflow:13097467:0`, "How do I ROLLBACK TO a SAVEPOINT?"); Q6 has `sql-insert.html` ON CONFLICT first, then four `lang_upsert.html` chunks; Q1 has an answer first, then the BEGIN page of 13 and of 17 (same in 15 and 17).

Results sha256 on the 10,559-chunk index: MiniLM `efd6ebc021f372d3c24cffe59f9f3f5545a44c10681623f7b535b4a370cd2499`, MiniLM with `--filter` `58135ed802df5fc8be48aadcba3a875981da0c78fa12b9f27908cc9c4f540913` (both the same as on the 10,489-chunk index), bge-reranker-base `551b11f834ff795fae980eb1f32dd8c9f9d05cdb54f4f6fc42bd95366ed2d400`.

The reranker was chosen on the first 10 queries (Q11 and Q12 were added later for the VACUUM page and SQLite statement rollback), and three of them are close in topic to role B's `b_eval/sample_questions.json` (serialization failures, WAL readers and writers, savepoints). The choice is not an evaluation result: the final evaluation uses role C's eval set.

`check_index.py` refuses an index built before `embeddings_sha256` and `format_sha256` were recorded. It checks the row count, order (chunk id hash), dimension and normalization, `embeddings_sha256`, the query instruction, the pinned revisions, and that the installed library versions and those in `meta.json` equal the pins in `requirements.txt`. It checks that the embedder and the default reranker are in the local Hugging Face cache at their pinned revisions (config and weights present, each file hashed against its blob name where the cache stores blobs by hash); bge-reranker-base is only reported. It loads 10 changed copies of the index and requires a refusal for each (other chunks, revision, max_seq_length, altered or missing hashes, one flipped bit in `embeddings.npy`, changed passage text, changed query instruction). It checks that no held-out answer is indexed and that no sample query shares 5 words in a row with a Stack Exchange title. It queries 50 random chunks with their own section or title and first sentence (50/50 in the hybrid top 10, 7 of them as another version whose `versions` lists the chunk; 50/50 with dense alone and 50/50 with BM25 alone, so this tests the wiring, not retrieval quality). It checks the version collapse against twins it computes itself: no hit of any search it runs (1,206 hits) repeats a text, every hit's `versions` is complete, 21 version phrases are detected or ignored as they should be (including `Npgsql version 15 with PostgreSQL 13` -> 13, and `node-postgres v13`, `with v13 of node-postgres`, `version 13 of pgbouncer` and `since version 17` -> none), and a text in 13, 15 and 17 that is in its own fused top 30 (`mvcc.html#MVCC:0`) comes back once, as 17 without a version, as 13 when the query names PostgreSQL 13 and as 15 with `version=15`, with k hits each time. It checks `search()` arguments, that the system filter returns no chunk of the other system and is applied before the top-50 cut, and that each `both` chunk is found under both filters. For the version filter it runs the 12 sample queries with `version=13`, `version=17` and `system="postgresql", version=15` (360 hits): no PostgreSQL doc or code hit of another version or chunk of another system, k hits each, nothing collapsed, Stack Exchange (298) and SQLite (89, including SQLite answers) hits still returned; the retriever's mask equals the allowed chunks it computes itself, the 72 first-stage lists equal the top 50 of them, and every hit's `bm25_rank` and `dense_rank` are its ranks in those lists. `version=17` equals `version="17"`, `system="sqlite"` with a version gives the same results as without one, `version="16"` is refused also with `system="sqlite"`, and a query that names PostgreSQL 13 without `version=` still returns a text found only in 17 (`transaction-iso.html#XACT-READ-COMMITTED:0`), which `version="13"` removes. Finally it re-embeds 256 chunks and compares them with the stored rows (max abs difference 2.3e-07) and rebuilds BM25 to compare its scores. It took 203 s on an idle CPU before the version-filter checks were added; the run with them took 648 s while another CPU-heavy job shared the 4 cores, so that time is not typical (the new checks add roughly 100 searches, about 2 minutes at the usual 1.1 s median).

## Run in Docker (A6)

`corpus/prepare_data.py` prepares what the app reads. A container is meant to run it on every start, before the app. There is no Dockerfile on this branch: role D writes it. Every run and timing below was measured on the host (Python 3.12, 4 CPU threads), not in a container.

Each step checks its output first and does work only when the output is missing or out of date, so a second start does nothing:

1. raw: `check_raw.py` and `check_stackexchange.py` must pass. `data/raw/` is the committed snapshot and is never fetched at run time (the live pages would change its bytes). If it is missing or altered (including one changed byte in `answers.jsonl`), the script stops.
2. chunks: builds the chunks into a temp file, runs `check_chunks.py` on it, and writes `$DATA_DIR/chunks/chunks.jsonl` only if that file is missing or differs. If `check_chunks.py` fails, the file in `$DATA_DIR` stays as it was. The bytes are the same as from `build_chunks.py` (the summary prints their sha256). The "passed" lines in the summary are the last output lines of the check scripts.
3. models: loads the embedder and the reranker that `RERANK_MODEL` selects from the Hugging Face cache at their pinned revisions. A model that is not there is downloaded, and so is one whose snapshot is in the cache but does not load. The summary says which case it was. `BAAI/bge-reranker-base` is downloaded only when `RERANK_MODEL` selects it.
4. index: `load_index` must accept `$DATA_DIR/index/`. If the index is missing, stale (`StaleIndexError`), or has a `meta.json` that is truncated or not a JSON object, the script downloads it when an index URL is set (see "Publishing the index" below); otherwise, or if the download fails or is refused, it runs `build_index.py` and then checks that the new index loads. If a build is cut off, the next start should find the index refused and build it again. This follows from those checks; it was not tested by cutting off a build.

The download only runs when the local index is missing or refused, and a current index is never fetched again. It fetches `meta.json` first and refuses it if its sha256 is not `INDEX_META_SHA256` (when that is set) or if its `chunks_sha256` is not the sha256 of the chunks, before it fetches the 32 MB `embeddings.npy` (at most the size the local chunk count gives, plus 64 KiB). Both files go to a temp directory, and `load_index` must accept them for the current chunks (chunks hash, chunk count and ids, model revision, `format_sha256`, and the `embeddings_sha256` of the downloaded `embeddings.npy`). Only then do they replace the files in `$DATA_DIR/index/`, one at a time with `os.replace` (first `embeddings.npy`, then `meta.json`). A reader between the two replacements gets `StaleIndexError` from the `embeddings_sha256` check, so it never uses a mixed index. If the download fails or is refused, the script logs `[index] index download from <host> failed: <reason>; building it instead` and builds. With `INDEX_DOWNLOAD_ONLY=1` it exits 1 instead (`prepare_data: FAILED: ... INDEX_DOWNLOAD_ONLY=1 forbids building it here`), and it also exits 1 if the index is refused and no URL is set. A refused download leaves `$DATA_DIR/index/` unchanged. Every request sends `Accept: application/octet-stream`. Both URLs and every redirect target must be https (plain http only to localhost, for a local server); a redirect to plain http elsewhere is refused, and so is a redirect from https to plain http, even to localhost. `INDEX_TOKEN` has its ends stripped (a secret file often ends with a newline); a token that still contains whitespace or a control character is refused without being shown. The script removes `INDEX_TOKEN` from its environment before the first step, so no child process gets it. The token is sent as `Authorization: Bearer <token>` only to the two URLs and not to a redirect target (GitHub redirects an asset to a signed storage URL that rejects a second credential). It is never printed: every message, the FAILED line and any traceback are redacted, including escaped forms of the token. The log shows the host and the URL path, without the query string or user info. `--check-only` prints `would download index: from <host>: ...` and sends no request. Downloads use `urllib` from the standard library, which honours `HTTPS_PROXY`, `HTTP_PROXY` and `NO_PROXY`; for a local plain-http server with a token, put localhost in `NO_PROXY` so the token does not go to a proxy in clear text.

| Variable | Default | Meaning |
|---|---|---|
| `DATA_DIR` (or `--data-dir`) | `data/` in the repository | holds `chunks/` and `index/`; put it on a volume |
| `CHUNKS_PATH` | unset | the app's chunks file (`app/config.py` in #41/#42; the app's default is `data/chunks/chunks.jsonl` in the repository). It must be `$DATA_DIR/chunks/chunks.jsonl` whenever `DATA_DIR` is not the repository's `data/`, and if it is set it must match: otherwise the script stops, because the app would read other chunks |
| `HF_HOME` | `~/.cache/huggingface` | the model cache; put it on a volume |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | or `BAAI/bge-reranker-base` or `none`; give the app the same value |
| `INDEX_URL` (or `--index-url`) | unset | base URL that serves `meta.json` and `embeddings.npy` (for example a GCS prefix); used only when the local index is missing or refused |
| `INDEX_META_URL`, `INDEX_EMBEDDINGS_URL` | unset | the two file URLs instead of `INDEX_URL`, both or neither (GitHub release asset API URLs); setting them together with `INDEX_URL` is an error |
| `INDEX_TOKEN` | unset | sent as `Authorization: Bearer <token>` (ends stripped; no whitespace or control characters inside); never printed, removed from the environment of child processes |
| `INDEX_META_SHA256` | unset | the expected sha256 of the downloaded `meta.json` (64 hex digits); another `meta.json` is refused. For the current index: `c4bf86eabaada0677f0a0fbc9780eb991b51b62498cb7b862c7df8aaeabe565e` |
| `INDEX_DOWNLOAD_ONLY` (or `--index-download-only`) | `0` | `1`: never build the index here; exit 1 if it is missing or refused and the download fails or no URL is set |

Mount the volume somewhere other than the repository's `data/` (for example `/data`): a volume over `data/` hides `data/raw/`, and the script stops.

The image needs:

- the repository with `corpus/`, `data/raw/` and `app/`, and `WORKDIR` at the repository root;
- the packages in `requirements.txt` (CPU torch first, see Index above) and in `app/requirements.txt` (streamlit, openai; on #41/#42);
- `VLLM_API_KEY` for the app's LLM calls (and `LLM_BASE_URL` if it is not the default; see `app/README.md`).

The first start, with empty volumes, downloads the models and builds the index. The cached snapshots are 418.7 MiB (439.0 MB) for bge-base-en-v1.5 and 87.6 MiB (91.8 MB) for MiniLM, measured with `du -sLb`. The A5 build of the 10,559 chunks took 1,896 s (32 min) on 4 CPU threads; earlier builds took up to 2,412 s. Later starts skip both steps while the volumes keep `DATA_DIR` and `HF_HOME`. Two such runs on the host took 13.0 s and 12.9 s: the chunks step took 7.7 s and 7.5 s, loading the two models 4.6 s and 4.8 s, the raw check 0.3 s, and the index check 0.4 s and 0.3 s. With a full cache, `prepare_data.py` also runs with `HF_HUB_OFFLINE=1`. On a fresh volume, start one container at a time: two first starts would both build the index.

The app on #41/#42 still loads `BM25Retriever.from_file(config.CHUNKS_PATH)`. It uses the chunks prepared here, but not the index: the index built at the first start is used only once the app switches to `HybridRetriever.from_file(config.CHUNKS_PATH)`, which finds the index in `$DATA_DIR/index/` next to the chunks.

Exit status: 0 ready, 1 failed, and with `--check-only` 2 if a step would do work. Every failure, including bad arguments and unexpected errors (whose traceback is kept), ends with the line `prepare_data: FAILED: <reason>` on stderr. `--check-only` changes nothing: it builds the chunks in a temp directory and reports what it would write, download or build. A missing index prints "would build index", and a stale or unreadable one prints "would rebuild index".

Entrypoint for role D's Dockerfile (add the Streamlit server flags you need):

```
WORKDIR /app
ENV DATA_DIR=/data CHUNKS_PATH=/data/chunks/chunks.jsonl HF_HOME=/data/hf
CMD ["sh", "-c", "python corpus/prepare_data.py && exec streamlit run app/streamlit_app.py"]
```

Here `/app` stands for the repository root in the image. The `&&` keeps the app from starting when the preparation fails.

`check_prepare.py` tests the script without building the index: `build_index` is replaced by a stub that fails the run unless the case expects a build. It runs these cases, on temp copies where files change, and requires every exit 1 to end with the FAILED line:

- current data: everything skipped, and no file under `data/` or in the cache changes, on two runs;
- chunks missing or altered: rebuilt with the same sha256;
- a `write_chunks` that drops a chunk: exit 1 with "check_chunks.py failed", and the chunks in the data dir unchanged;
- stale, truncated or non-object `meta.json`, or a missing index: `--check-only` reports "would rebuild index" or "would build index" and exits 2, and the real run calls `build_index` once with the `DATA_DIR` paths. A `build_index` that raises ends with its traceback and the FAILED line;
- `data/raw/` altered (a doc, code or `answers.jsonl` byte), missing, or with an extra file: exit 1 with the check's message;
- a data dir inside `data/raw/`, `CHUNKS_PATH` unset or pointing elsewhere, and bad arguments: exit 1;
- models: an empty cache gives "not in the cache, would download", or offline a clear failure; a snapshot without weights gives "in the cache but failed to load"; `RERANK_MODEL` set to `none`, bge-reranker-base or an unknown name;
- the missing reranker is downloaded into a temp `HF_HOME`, byte-identical to the local cache. This case needs network; `--no-network` skips it;
- index download from a local `http.server` that serves copies of `data/index/`: a missing or refused index is downloaded, verified and byte-identical to `data/index/`, the build stub is not called, and no temp file is left behind; a second run sends no request; `--check-only` reports "would download index: from 127.0.0.1:<port>: ..." and sends no request. An altered `meta.json`, a truncated `embeddings.npy`, a `meta.json` for other chunks (then `embeddings.npy` is never requested), a `meta.json` without `embeddings_sha256`, a 404, a refused connection, a redirect to plain http on another host (and, calling the redirect handler directly, a redirect from https to http on localhost) and a `meta.json` that does not match `INDEX_META_SHA256` are each logged with the reason, and then the build stub runs once; with the right `INDEX_META_SHA256` the download is accepted. With `INDEX_DOWNLOAD_ONLY=1`, a bad download or a missing URL ends with exit 1 and the FAILED line, the stub is not called, and the index dir is unchanged. A server that requires `Authorization: Bearer <token>` answers 401 without the token or with a wrong one. GitHub-like asset URLs need `Accept: application/octet-stream` and redirect to a path that rejects any `Authorization` header, so the token must not follow the redirect. A token with a trailing `\n` or `\r\n`, or surrounding spaces, is stripped, and the server gets the stripped token. No part of a token, raw or escaped, appears in the output, also not in a traceback whose message contains the token, and the build stub sees no `INDEX_TOKEN` in its environment. Bad settings end with exit 1 before any step: one of the two explicit URLs without the other, `INDEX_URL` together with them, a `file://` URL, plain http to another host (with or without a token), an `INDEX_META_SHA256` that is not 64 hex digits, a token with a tab, a space or a CR LF inside, and `INDEX_DOWNLOAD_ONLY=yes`.

The whole check took 848 s here (390 s before the download cases were added).

## Publishing the index

The image does not have to build the index (about 32 to 40 min on CPU). Publish `data/index/` once per chunks build, and let `prepare_data.py` download it at image build. `load_index` refuses the download if it does not belong to the chunks, the embedding revision or the passage format, and then the build fails or falls back to `build_index.py` (see step 4 above).

The current files (the 10,559-chunk build, chunks sha256 `9dd51da30c111582034f1e63164faf260dd76f3137ab6956e7b459c9090b97b6`):

| File | Bytes | sha256 |
|---|---|---|
| `meta.json` | 1,062 | `c4bf86eabaada0677f0a0fbc9780eb991b51b62498cb7b862c7df8aaeabe565e` |
| `embeddings.npy` | 32,437,376 | `c852bbca32e315e6f17c9668a01b43b3b7724ccd3422f3113027ef35ba788be2` |

`meta.json` records `embeddings_sha256` = `c852bbca32e3...` and `chunks_sha256` = `9dd51da30c11...`.

### 1. Release (role A, on a machine with `gh` logged in)

The repository is private, so the assets can only be downloaded with a token. Name the tag after the first 12 characters of the chunks sha256, so a new chunks build gets a new release. `--target` must be a commit that is already on GitHub.

```
sha256sum data/index/meta.json data/index/embeddings.npy        # must match the table above
python corpus/prepare_data.py --check-only                       # "[index] skipped: ... matches the chunks (10559 rows)"
gh release create index-9dd51da30c11 data/index/meta.json data/index/embeddings.npy \
  --repo verified-rag-db-transactions/verified-rag-db-transactions --target "$(git rev-parse HEAD)" \
  --title "Index for chunks 9dd51da30c11 (10,559 chunks)" \
  --notes "data/index/ from corpus/build_index.py for data/chunks/chunks.jsonl sha256 9dd51da30c111582034f1e63164faf260dd76f3137ab6956e7b459c9090b97b6. meta.json sha256 c4bf86eabaada0677f0a0fbc9780eb991b51b62498cb7b862c7df8aaeabe565e, embeddings.npy sha256 c852bbca32e315e6f17c9668a01b43b3b7724ccd3422f3113027ef35ba788be2."
gh api repos/verified-rag-db-transactions/verified-rag-db-transactions/releases/tags/index-9dd51da30c11 \
  --jq '.assets[] | [.name, .size, .url] | @tsv'
```

The last command prints the API URL of each asset, `https://api.github.com/repos/verified-rag-db-transactions/verified-rag-db-transactions/releases/assets/<id>`. These are `INDEX_META_URL` and `INDEX_EMBEDDINGS_URL`. The `browser_download_url` (`https://github.com/.../releases/download/...`) does not accept a token for a private repository, so use the API URLs. After posting, reload the release page and check that its notes end with the text above (no footer added by a tool).

Check the release from a clean data dir before handing it on. The download must be verified and must not build:

```
D=$(mktemp -d)
DATA_DIR=$D CHUNKS_PATH=$D/chunks/chunks.jsonl INDEX_DOWNLOAD_ONLY=1 \
INDEX_META_URL=https://api.github.com/repos/verified-rag-db-transactions/verified-rag-db-transactions/releases/assets/<meta id> \
INDEX_EMBEDDINGS_URL=https://api.github.com/repos/verified-rag-db-transactions/verified-rag-db-transactions/releases/assets/<embeddings id> \
INDEX_META_SHA256=c4bf86eabaada0677f0a0fbc9780eb991b51b62498cb7b862c7df8aaeabe565e \
INDEX_TOKEN="$(gh auth token)" python corpus/prepare_data.py
# expect: [index] downloaded index: from api.github.com (...): verified, pinned by INDEX_META_SHA256, 10559 rows,
#         meta.json sha256 c4bf86eabaad, embeddings.npy 32437376 bytes, sha256 c852bbca32e3
```

The token for the image needs read access to this repository's contents and nothing else. The owner creates it as a fine-grained personal access token: resource owner `verified-rag-db-transactions` (the organization), only this repository, Repository permissions > Contents: Read-only. Give it a short expiry, and give it to role D through the project's secret store, not in chat or in the repository.

### 2. Image build (role D)

Download the index at image build and bake it into the image together with the models, so Cloud Run starts without network access to GitHub or Hugging Face and never builds. Pass the token as a BuildKit secret: unlike a build argument, it does not stay in the image or its history. The asset URLs are not secret and can be build arguments.

#### Dockerfile excerpt (untested)

The `# syntax` line must be the first line of the file, and the base image and the package installs (CPU torch first, see Index above) come before `COPY . .`. Add `data/index/` and `data/chunks/` to `.dockerignore`, so the image always gets the published index and never a local copy.

```
# syntax=docker/dockerfile:1
...
WORKDIR /app
COPY . .
ENV HF_HOME=/opt/hf
ARG INDEX_META_URL
ARG INDEX_EMBEDDINGS_URL
ARG INDEX_META_SHA256
RUN --mount=type=secret,id=index_token \
    INDEX_TOKEN="$(cat /run/secrets/index_token)" INDEX_DOWNLOAD_ONLY=1 python corpus/prepare_data.py
ENV HF_HUB_OFFLINE=1 INDEX_DOWNLOAD_ONLY=1
CMD ["sh", "-c", "python corpus/prepare_data.py && exec streamlit run app/streamlit_app.py"]
```

The `RUN` step runs with the default data dir (`data/` in the repository), downloads the two models into `/opt/hf`, writes `data/chunks/chunks.jsonl`, and downloads and verifies `data/index/`. If the download fails, the build fails (`INDEX_DOWNLOAD_ONLY=1`); it never starts the 40-min build. At container start, `prepare_data.py` finds everything current, offline (`HF_HUB_OFFLINE=1`), and the app starts. Do not set `DATA_DIR` to a volume on Cloud Run: an empty volume has no index, and the start would then need the URL and the token.

#### cloudbuild.yaml excerpt (untested)

The secret `index-token` holds the token in Secret Manager.

```
steps:
- name: gcr.io/cloud-builders/docker
  entrypoint: bash
  env: ["DOCKER_BUILDKIT=1"]
  secretEnv: ["INDEX_TOKEN"]
  args:
  - -c
  - |
    printf %s "$$INDEX_TOKEN" > /workspace/index_token
    docker build --secret id=index_token,src=/workspace/index_token \
      --build-arg INDEX_META_URL=https://api.github.com/repos/verified-rag-db-transactions/verified-rag-db-transactions/releases/assets/<meta id> \
      --build-arg INDEX_EMBEDDINGS_URL=https://api.github.com/repos/verified-rag-db-transactions/verified-rag-db-transactions/releases/assets/<embeddings id> \
      --build-arg INDEX_META_SHA256=c4bf86eabaada0677f0a0fbc9780eb991b51b62498cb7b862c7df8aaeabe565e \
      -t "$_IMAGE" .
    rm -f /workspace/index_token
availableSecrets:
  secretManager:
  - versionName: projects/$PROJECT_ID/secrets/index-token/versions/latest
    env: INDEX_TOKEN
```

For a local build (untested): `docker build --secret id=index_token,env=INDEX_TOKEN --build-arg INDEX_META_URL=... --build-arg INDEX_EMBEDDINGS_URL=... .` with `INDEX_TOKEN` exported.

The index can also be hosted in a GCS bucket: `gsutil cp data/index/meta.json data/index/embeddings.npy gs://<bucket>/index-9dd51da30c11/`, then `INDEX_URL=https://storage.googleapis.com/<bucket>/index-9dd51da30c11`, and, for a private bucket, `INDEX_TOKEN` set to an OAuth access token (`gcloud auth print-access-token`) of an account that can read the objects.

Tested on Dec 3 with the release `index-9dd51da30c11` and with a private GCS bucket holding the same two files, each time with `INDEX_DOWNLOAD_ONLY=1` and an empty data dir: the GitHub release download (`INDEX_META_URL` + `INDEX_EMBEDDINGS_URL` and a token) ended with a verified index; the GCS download (`INDEX_URL`, `INDEX_TOKEN` from `gcloud auth print-access-token`, `INDEX_META_SHA256` set, empty `HF_HOME`) logged "verified, pinned by INDEX_META_SHA256, 10559 rows" in 87 s, mostly model downloads, and a second run with `HF_HUB_OFFLINE=1` skipped every step (12 s). Not tested: the Dockerfile and `cloudbuild.yaml` excerpts. `check_prepare.py` tests the download logic against a local server that behaves like the GitHub asset API (token required, `Accept: application/octet-stream`, a redirect to a path that rejects the token).

## Sources and licenses

| Part | Source | Pin | License |
|---|---|---|---|
| PostgreSQL docs 13 / 15 / 17 | postgresql.org/docs/&lt;ver&gt;/, one HTML page per URL | live page, fetch time in the ingest log | PostgreSQL License |
| PostgreSQL source | github.com/postgres/postgres | REL_17_12 `702b3dc`, REL_15_20 `6a84c51`, REL_13_23 `89df812` (13 is end of life; 13.23 is its final release) | PostgreSQL License |
| SQLite docs | sqlite.org, one HTML page per URL | live page (3.54.1 at fetch time) | Public domain |
| SQLite source + tests | github.com/sqlite/sqlite | version-3.54.1, git `5752022`, Fossil check-in `555e07ef` | Public domain |
| Q&amp;A | Stack Overflow and DBA Stack Exchange, API v2.3 | answer id + fetch time | CC BY-SA 2.5 / 3.0 / 4.0, per answer from the API's `content_license` |

Every doc and code file has its URL in `sources.csv`. Every code file has its commit and sha256 (plus top-level function names for .c files) in `code_manifest.csv`. Every answer stores its answer URL, author name and profile URL, license, score, accepted flag, creation and last-edit dates, and question id. The question id lets later steps leave the evaluation questions out of the index.

## Answers to index

`stackexchange_ids.csv` is the curated list of Stack Exchange answers to index: 2,925 answers from 2,210 questions (postgresql 2,197, sqlite 725, both 3). It is the 3,270 collected answers minus 345 removed by role C, in three groups:

- 240 removed in the earlier curation:
  - answers about another database (MySQL, SQL Server, Oracle and so on) whose questions also carry a `postgresql` or `sqlite` tag, so they were labeled with the wrong system, and
  - evaluation questions and close duplicates of them.
- 103 answers from 59 questions held out for the trap set. They are listed, with the same columns, in `stackexchange_holdout_ids.csv`. The final eval hold-out list, `eval/eval_holdout_ids.csv` (#45), is wider: its questions cover 251 collected answers from 126 questions, none of them in `stackexchange_ids.csv`. Those 251 are these 103, the 2 near-duplicates below and 146 of the 240 from the earlier curation; the other 94 of the 240 were removed in label curation only.
- 2 answers to Stack Overflow question 13531115, which shares a long quoted passage with held-out question 2775595 (answer 2776934), so it counts as a near-duplicate.

`data/raw/stackexchange/answers.jsonl` keeps all 3,270 answers as collected. The index must contain exactly the answers in `stackexchange_ids.csv`, and eval and trap questions come from outside it. Edit this file by hand: `export_stackexchange_ids.py` wrote the first version and now refuses to overwrite it. `check_stackexchange.py` checks that every listed answer exists in `answers.jsonl` and that the held-out answers, their questions and the near-duplicate question are not in the list.

## Counts (from check_raw.py and check_stackexchange.py)

| Part | Files / answers | Notes |
|---|---|---|
| PostgreSQL docs | 13: 35, 15: 34, 17: 48 | plus the license page |
| SQLite docs | 19 | plus the copyright page |
| PostgreSQL source | 13: 15, 15: 15, 17: 16 | xact.c, lmgr/, snapmgr.c, heapam_visibility.c, the READMEs and more; 17 also has executor/execProcnode.c |
| SQLite source + tests | 72 | 3 source files, 69 test files |
| All raw files | 256, 0 failed | 10,611,888 bytes |
| Stack Exchange answers | 3,270 collected, 2,925 to index, 103 held out for the trap set | collected: dba 654, stackoverflow 2,616; postgresql 2,435, sqlite 831, both 4; CC BY-SA 3.0: 1,643, 4.0: 1,379, 2.5: 248 |

The doc and source sets were widened once at the evaluation lead's request, so that trap answers on ON CONFLICT, vacuum and SQLite threading are backed by corpus sources. The additions are 14 PostgreSQL 17 pages (sql-insert, routine-vacuuming, queries-with, plpgsql-transactions, plpgsql-structure, protocol-flow, spi-visibility, sql-createtrigger, sql-prepare, storage-fsm, warm-standby, monitoring-stats, app-psql, app-pgdump), 3 PostgreSQL 13 pages (sql-call, plpgsql-transactions, sql-createtablespace), `src/backend/executor/execProcnode.c` for PostgreSQL 17, and 7 SQLite pages (threadsafe, rescode, c3ref/step, c3ref/busy_handler, lang_createtrigger, lang_conflict, cli). They were fetched with the same scripts and pins as the rest.

The SQLite UPSERT page (`lang_upsert.html`) was added later, because a retrieval spot check on `INSERT ... ON CONFLICT DO UPDATE` in SQLite found no page that documents it: `lang_conflict.html` covers the ON CONFLICT conflict-resolution clause on constraints (ROLLBACK, ABORT, FAIL, IGNORE, REPLACE), a different feature that the page itself tells apart from UPSERT. It was fetched with `fetch_docs.py`, which skipped every existing file.

The PostgreSQL VACUUM reference page (`sql-vacuum.html`) for 13, 15 and 17 was added after role B found that verified mode let through a wrong answer about running VACUUM in a transaction: no indexed page said that `VACUUM` cannot be executed inside a transaction block. Each of the three pages says so in its Notes section (chunks `doc:postgresql:13:sql-vacuum.html#id-1.9.3.183.8:0`, `doc:postgresql:15:sql-vacuum.html#id-1.9.3.184.8:0` and `doc:postgresql:17:sql-vacuum.html#id-1.9.3.184.8:0`; `check_chunks.py` checks this). They were fetched the same way (three new files, three ingest log lines).

## Gaps and differences from the source research

- PostgreSQL 13 has no `checksums.html` and no `mvcc-serialization-failure-handling.html`, so its base set is 31 pages, not 33.
- PostgreSQL publishes no HTML tarball (PDF only), so docs are fetched per page from the live site. The version in the URL is the major version, and the page shows its latest minor release.
- SQLite `pragma.html` covers journal_mode and locking_mode as anchors. It is one file.
- Stack Exchange: the Data Explorer returned 403, and the data dump now requires a separate usage agreement, so the API is used instead.
  - Tag names differ by site: dba uses `transaction`, Stack Overflow uses `transactions`, and only Stack Overflow has `wal`.
  - The API's `has_more` can be false before the last page, so paging uses `total`.
- The plan targeted about 5k answers. Questions that pair `postgresql` or `sqlite` with a transaction tag (transactions, isolation, locking, MVCC, deadlocks, savepoints, VACUUM and so on) yield 3,270 answers with score >= 1. The other options were score-0 answers or answers about other databases, so we stopped there.

## EDA (A7)

```
.venv/Scripts/python corpus/eda.py     # needs data/chunks/chunks.jsonl (build_chunks.py), writes corpus/eda/
```

PNG export uses kaleido, which needs a Chromium. If it finds none, point it at one: `BROWSER_PATH=/path/to/chrome`.

Outputs in `corpus/eda/`: `eda_tables.md` (chunks by source type x system x version, chunk length, Stack Exchange collected/indexed/held out, scores and licenses, raw files and bytes, top code files, doc pages) and four figures made with plotly, each as a static PNG for the report (1000x600, scale 2) and an interactive HTML (loads plotly.js from the CDN): `chunks_by_source_system`, `chunk_length_hist`, `se_score_distribution` (share of answers with score >= x, indexed vs held out) and `chunks_per_pg_version`. The script asserts the totals from the checks (10,559 chunks, 256 raw files, 2,925 indexed answers) and the Stack Exchange split (251 held-out answers from 126 of the 292 questions in `eval/eval_holdout_ids.csv`, none of them indexed, the 103 in `stackexchange_holdout_ids.csv` among them; 94 excluded) and gives the same bytes on every run on one machine. Key facts, all from `eda_tables.md`:

- Code is the largest source (4,818 chunks), then Stack Exchange (3,650) and docs (2,091); the PostgreSQL 17 docs have 785 chunks against 351 for 13 and 363 for 15, mostly because of 13 pages fetched only for 17 (such as app-psql and monitoring-stats), which add 407 chunks; the 32 pages shared by all three versions give 337, 358 and 370.
- Median chunk length is 750.5 characters for Stack Exchange, 995 for docs and 1,064.5 for code; the longest chunk is 1,500 in all three.
- Of 3,270 collected answers, 2,925 are indexed, 251 held out (every collected answer whose question is in `eval/eval_holdout_ids.csv`, which includes near-duplicates of eval questions) and 94 dropped in label curation. A typical indexed answer has a score of 2 (median; 1 in 10 has 11 or more), and half (50.1%) were accepted by the asker. Held-out answers score higher (median 4, p90 20). Their accepted share is lower (37.5%) because held-out questions have more answers each (1.99 vs 1.32) and a question accepts at most one; per question, 74.6% of held-out questions have an accepted answer against 66.3% of indexed ones.
- `btree.c` (397), `pager.c` (284) and the three `xact.c` files (175 to 187) have the most chunks of the 118 code files.
