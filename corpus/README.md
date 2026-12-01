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

`build_chunks.py` splits `data/raw/` into 10,479 chunks of at most 1,500 characters (about 400 tokens, under the 512-token limit of bge-base and the reranker). The output is the same on every run, so chunk ids are stable.

- Docs (2,011): split by section. PostgreSQL sections come from `<div class="sect2" id=...>`, SQLite sections from headings and the per-PRAGMA markers. `url` links to the section anchor. SVG syntax diagrams (78 on 6 SQLite pages, such as `lang_createtrigger.html`) are skipped: their labels repeat the grammar as bare keyword lists, which would outrank the real page for a question like ON CONFLICT. The show/hide toggles above the diagrams (77 on 6 pages, each a paragraph such as `conflict-clause: hide`) are removed too.
- Code (4,818): C files split by top-level function, together with the comment above it. Test files are split by test group, and READMEs by heading. Long functions are cut at blank lines into about equal parts. `url` is a GitHub permalink to the exact lines at the pinned commit.
- Stack Exchange (3,650): the 2,925 answers in `stackexchange_ids.csv`, split by paragraph when long. Answers not in that list are not indexed. Each chunk keeps its author, license and question id.

No chunk crosses a section, function or answer. `check_chunks.py` checks that every code chunk matches its lines in the raw file, that every non-blank code line and every manifest function is in a chunk, that every doc anchor exists in its page, that no doc chunk contains a diagram-only label run (3 consecutive `<svg>` label words that occur nowhere else in the page) or a show/hide toggle line (`name: show` or `name: hide`), and that the index holds exactly the answers in `stackexchange_ids.csv`.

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
.venv/Scripts/python corpus/sample_retrieval.py [--filter] [--index DIR]   # top 5 for the 10 queries in sample_queries.txt
```

`build_index.py` embeds every chunk (title, section and symbols, then the text) with bge-base-en-v1.5 and writes `data/index/embeddings.npy` (one L2-normalized float32 row of 768 per chunk, in chunk order) and `meta.json` (chunks file sha256, chunk id hash, `embeddings_sha256` of `embeddings.npy`, `format_sha256` of every passage text as embedded plus the query instruction, the query instruction itself, model and revision, the versions of Python and of the ten libraries pinned in `requirements.txt`, build time). `data/index/` is not committed: it is rebuilt from `data/chunks/` (A6 runs the build in Docker). For 10,479 chunks the build took 2,412 s (40 min) on 4 CPU threads, and the index is 32,192,678 bytes: `embeddings.npy` is 32,191,616 bytes (10,479 x 768 x 4 plus a 128-byte header) and `meta.json` 1,062 bytes. `requirements.txt` also pins tokenizers, huggingface_hub, safetensors, scipy and scikit-learn (the last two are required by sentence-transformers).

`hybrid_retriever.py` has `HybridRetriever` with the same `search(query, k=6, system=None)` as the app's `BM25Retriever`, and `from_file(chunks_path)` loads the index from `data/index/` next to `data/chunks/`. A search:

1. applies the system filter before any cut (`postgresql` or `sqlite`; chunks tagged `both` match either; `None` or `""` means no filter, as in `BM25Retriever`; any other value raises `ValueError`),
2. takes the BM25 top 50 (same tokenizer and text as `app/retrieval.py`) and the dense top 50 (query prefixed with `Represent this sentence for searching relevant passages: `), or the top k of each if k > 50,
3. fuses the two lists with reciprocal rank fusion (k = 60),
4. reranks the top 30 (the top k if k > 30) with a cross-encoder and returns the top k.

Each hit is the chunk plus `retrieval_score` (reranker logit), `bm25_rank` and `dense_rank`. `search` always returns k hits, fewer only if the filter allows fewer than k chunks: there is no relevance cut-off, so an off-topic query also gets k hits and `HybridRetriever` never returns `[]` (k < 1 raises `ValueError`). The app's `BM25Retriever` returned `[]` only when no word of the query occurs in any chunk. `retrieval_score` can serve as an off-topic signal with a threshold tuned on labelled questions; the retriever sets none.

The retriever refuses an index (`StaleIndexError`, "rebuild with corpus/build_index.py") whose meta does not match the chunks file, the embedding revision or `max_seq_length`, whose `embeddings.npy` differs from `embeddings_sha256`, whose passage text or query instruction differs from `format_sha256`, or whose `meta.json` lacks either hash (an index built before these checks). So rebuild the index after every chunk change and every change to `passage_text` or `QUERY_INSTRUCTION`. The module imports numpy and rank_bm25; `load_embedder` and `load_reranker`, which every `HybridRetriever` calls, also import sentence-transformers and torch.

| Role | Model | Pinned revision |
|---|---|---|
| Embeddings | `BAAI/bge-base-en-v1.5` | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` |
| Reranker (default) | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` |
| Reranker (option) | `BAAI/bge-reranker-base` | `2cfc18c9415c912f9d8155881c133215df768a70` |

`RERANK_MODEL` picks the reranker (`none` returns the fused order). Per-query time on 4 CPU threads over the 10 sample queries, model already loaded, on the 10,479-chunk index:

| Reranker | Search median | Search max | Rerank median |
|---|---|---|---|
| ms-marco-MiniLM-L-6-v2 | 1.41 s | 1.83 s | 1.26 s |
| bge-reranker-base | 9.73 s | 11.19 s | 9.64 s |

Times vary between runs (other bge-reranker-base runs had medians of 8.05 s and 9.70 s, and one a 21.98 s max). Loading the retriever (chunks, BM25, both models) takes about 7 s with MiniLM and about 10 s with bge-reranker-base.

MiniLM is the default because it is 5 to 7 times faster, and bge-reranker-base did not give a clearly better top 5 on the sample queries: on the 10,478-chunk index it was better on Q9 (it adds the checkpoint sections of `wal.html`) and worse on Q1 (three copies of the BEGIN page instead of answers about COMMIT in procedures) and Q3 (no SKIP LOCKED answer). On the 10,479-chunk index, Q6 (SQLite upsert with ON CONFLICT DO UPDATE) without the filter puts three `lang_upsert.html` chunks at 1, 2 and 4 with MiniLM, and the PostgreSQL `sql-insert.html` ON CONFLICT section first with bge-reranker-base, then four `lang_upsert.html` chunks. Before the UPSERT page was added, all five Q6 hits were PostgreSQL chunks. Q6 still has two PostgreSQL hits (3 and 5) with MiniLM without the filter; with `--filter` all five are SQLite chunks, and the verifier in #41 passes the detected system as the filter. Q10 (SAVEPOINT in PostgreSQL vs SQLite) returns only the PostgreSQL `sql-rollback-to` and `sql-savepoint` Compatibility sections, the same section from 13, 15 and 17: the three PostgreSQL versions take slots that a cross-system question needs. Results sha256 on the 10,479-chunk index: MiniLM `fda42eece43784812b9e2f651a8be26ce2b8491470f9031a6a59f5d168251713`, MiniLM with `--filter` `9df4839f5fb4f1ffdc52297ae9f2cc8d2a44177531bd3ed1bf79f9d61590dc05`, bge-reranker-base `419a17d31186bcd929f0cf4db6839b60089f2f75788b9af920f642e06e1c8b14`.

The reranker was chosen on these 10 queries, and three of them are close in topic to role B's `b_eval/sample_questions.json` (serialization failures, WAL readers and writers, savepoints). The choice is not an evaluation result: the final evaluation uses role C's eval set.

`check_index.py` refuses an index built before `embeddings_sha256` and `format_sha256` were recorded. It checks the row count, order (chunk id hash), dimension and normalization, `embeddings_sha256`, the query instruction, the pinned revisions, and that the installed library versions and those in `meta.json` equal the pins in `requirements.txt`. It checks that the embedder and the default reranker are in the local Hugging Face cache at their pinned revisions (config and weights present, each file hashed against its blob name where the cache stores blobs by hash); bge-reranker-base is only reported. It loads 10 changed copies of the index and requires a refusal for each (other chunks, revision, max_seq_length, altered or missing hashes, one flipped bit in `embeddings.npy`, changed passage text, changed query instruction). It checks that no held-out answer is indexed and that no sample query shares 5 words in a row with a Stack Exchange title. It queries 50 random chunks with their own section or title and first sentence (50/50 in the hybrid top 10, 50/50 with dense alone and 50/50 with BM25 alone, so this tests the wiring, not retrieval quality). It checks `search()` arguments, that the system filter returns no chunk of the other system and is applied before the top-50 cut, and that each `both` chunk is found under both filters. Finally it re-embeds 256 chunks and compares them with the stored rows (max abs difference 2.3e-07) and rebuilds BM25 to compare its scores. It takes about 4 minutes.

## Run in Docker (A6)

`corpus/prepare_data.py` prepares what the app reads. A container is meant to run it on every start, before the app. There is no Dockerfile on this branch: role D writes it. Every run and timing below was measured on the host (Python 3.12, 4 CPU threads), not in a container.

Each step checks its output first and does work only when the output is missing or out of date, so a second start does nothing:

1. raw: `check_raw.py` and `check_stackexchange.py` must pass. `data/raw/` is the committed snapshot and is never fetched at run time (the live pages would change its bytes). If it is missing or altered (including one changed byte in `answers.jsonl`), the script stops.
2. chunks: builds the chunks into a temp file, runs `check_chunks.py` on it, and writes `$DATA_DIR/chunks/chunks.jsonl` only if that file is missing or differs. If `check_chunks.py` fails, the file in `$DATA_DIR` stays as it was. The bytes are the same as from `build_chunks.py` (sha256 `6a8902aa877b…` for the 10,481 chunks). The "passed" lines in the summary are the last output lines of the check scripts.
3. models: loads the embedder and the reranker that `RERANK_MODEL` selects from the Hugging Face cache at their pinned revisions. A model that is not there is downloaded, and so is one whose snapshot is in the cache but does not load. The summary says which case it was. `BAAI/bge-reranker-base` is downloaded only when `RERANK_MODEL` selects it.
4. index: `load_index` must accept `$DATA_DIR/index/`. If the index is missing, stale (`StaleIndexError`), or has a `meta.json` that is truncated or not a JSON object, the script runs `build_index.py` and then checks that the new index loads. If a build is cut off, the next start should find the index refused and build it again. This follows from those checks; it was not tested by cutting off a build.

| Variable | Default | Meaning |
|---|---|---|
| `DATA_DIR` (or `--data-dir`) | `data/` in the repository | holds `chunks/` and `index/`; put it on a volume |
| `CHUNKS_PATH` | unset | the app's chunks file (`app/config.py` in #41/#42; the app's default is `data/chunks/chunks.jsonl` in the repository). It must be `$DATA_DIR/chunks/chunks.jsonl` whenever `DATA_DIR` is not the repository's `data/`, and if it is set it must match: otherwise the script stops, because the app would read other chunks |
| `HF_HOME` | `~/.cache/huggingface` | the model cache; put it on a volume |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | or `BAAI/bge-reranker-base` or `none`; give the app the same value |

Mount the volume somewhere other than the repository's `data/` (for example `/data`): a volume over `data/` hides `data/raw/`, and the script stops.

The image needs:

- the repository with `corpus/`, `data/raw/` and `app/`, and `WORKDIR` at the repository root;
- the packages in `requirements.txt` (CPU torch first, see Index above) and in `app/requirements.txt` (streamlit, openai; on #41/#42);
- `VLLM_API_KEY` for the app's LLM calls (and `LLM_BASE_URL` if it is not the default; see `app/README.md`).

The first start, with empty volumes, downloads the models and builds the index. The cached snapshots are 418.7 MiB (439.0 MB) for bge-base-en-v1.5 and 87.6 MiB (91.8 MB) for MiniLM, measured with `du -sLb`. The A5 build of the 10,479 chunks took 2,412 s (40 min) on 4 CPU threads. Later starts skip both steps while the volumes keep `DATA_DIR` and `HF_HOME`. Two such runs on the host took 13.0 s and 12.9 s: the chunks step took 7.7 s and 7.5 s, loading the two models 4.6 s and 4.8 s, the raw check 0.3 s, and the index check 0.4 s and 0.3 s. With a full cache, `prepare_data.py` also runs with `HF_HUB_OFFLINE=1`. On a fresh volume, start one container at a time: two first starts would both build the index.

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
- the missing reranker is downloaded into a temp `HF_HOME`, byte-identical to the local cache. This case needs network; `--no-network` skips it.

The whole check took 390 s here.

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
- 103 answers from 59 questions held out for the trap set. They are listed, with the same columns, in `stackexchange_holdout_ids.csv`.
- 2 answers to Stack Overflow question 13531115, which shares a long quoted passage with held-out question 2776934, so it counts as a near-duplicate.

`data/raw/stackexchange/answers.jsonl` keeps all 3,270 answers as collected. The index must contain exactly the answers in `stackexchange_ids.csv`, and eval and trap questions come from outside it. Edit this file by hand: `export_stackexchange_ids.py` wrote the first version and now refuses to overwrite it. `check_stackexchange.py` checks that every listed answer exists in `answers.jsonl` and that the held-out answers, their questions and the near-duplicate question are not in the list.

## Counts (from check_raw.py and check_stackexchange.py)

| Part | Files / answers | Notes |
|---|---|---|
| PostgreSQL docs | 13: 34, 15: 33, 17: 47 | plus the license page |
| SQLite docs | 19 | plus the copyright page |
| PostgreSQL source | 13: 15, 15: 15, 17: 16 | xact.c, lmgr/, snapmgr.c, heapam_visibility.c, the READMEs and more; 17 also has executor/execProcnode.c |
| SQLite source + tests | 72 | 3 source files, 69 test files |
| All raw files | 253, 0 failed | 10,511,614 bytes |
| Stack Exchange answers | 3,270 collected, 2,925 to index, 103 held out for the trap set | collected: dba 654, stackoverflow 2,616; postgresql 2,435, sqlite 831, both 4; CC BY-SA 3.0: 1,643, 4.0: 1,379, 2.5: 248 |

The doc and source sets were widened once at the evaluation lead's request, so that trap answers on ON CONFLICT, vacuum and SQLite threading are backed by corpus sources. The additions are 14 PostgreSQL 17 pages (sql-insert, routine-vacuuming, queries-with, plpgsql-transactions, plpgsql-structure, protocol-flow, spi-visibility, sql-createtrigger, sql-prepare, storage-fsm, warm-standby, monitoring-stats, app-psql, app-pgdump), 3 PostgreSQL 13 pages (sql-call, plpgsql-transactions, sql-createtablespace), `src/backend/executor/execProcnode.c` for PostgreSQL 17, and 7 SQLite pages (threadsafe, rescode, c3ref/step, c3ref/busy_handler, lang_createtrigger, lang_conflict, cli). They were fetched with the same scripts and pins as the rest.

The SQLite UPSERT page (`lang_upsert.html`) was added later, because a retrieval spot check on `INSERT ... ON CONFLICT DO UPDATE` in SQLite found no page that documents it: `lang_conflict.html` covers the ON CONFLICT conflict-resolution clause on constraints (ROLLBACK, ABORT, FAIL, IGNORE, REPLACE), a different feature that the page itself tells apart from UPSERT. It was fetched with `fetch_docs.py`, which skipped every existing file.

## Gaps and differences from the source research

- PostgreSQL 13 has no `checksums.html` and no `mvcc-serialization-failure-handling.html`, so its base set is 31 pages, not 33.
- PostgreSQL publishes no HTML tarball (PDF only), so docs are fetched per page from the live site. The version in the URL is the major version, and the page shows its latest minor release.
- SQLite `pragma.html` covers journal_mode and locking_mode as anchors. It is one file.
- Stack Exchange: the Data Explorer returned 403, and the data dump now requires a separate usage agreement, so the API is used instead.
  - Tag names differ by site: dba uses `transaction`, Stack Overflow uses `transactions`, and only Stack Overflow has `wal`.
  - The API's `has_more` can be false before the last page, so paging uses `total`.
- The plan targeted about 5k answers. Questions that pair `postgresql` or `sqlite` with a transaction tag (transactions, isolation, locking, MVCC, deadlocks, savepoints, VACUUM and so on) yield 3,270 answers with score >= 1. The other options were score-0 answers or answers about other databases, so we stopped there.
