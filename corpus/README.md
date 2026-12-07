# Corpus (tasks A1-A7)

Scripts that turn the raw sources into the chunks and the hybrid index the app and the verifier search. The downloaded sources are committed in `data/raw/` as one frozen snapshot, so the index and the evaluation all use the same copy. It holds only the source files and their `_ingest_log.csv` files; run state (the Stack Exchange API cache and `_progress.json`) is gitignored. Doc pages are fetched live and Stack Exchange answers can be edited, so a rebuild of the snapshot may not match it. Data licenses are in `data/LICENSE`.

Counts, chunk lengths and the other corpus statistics are in Section 4 of the report and in `corpus/eda/eda_tables.md`, which `eda.py` generates. This file covers how to rebuild and check the data and the interfaces other parts of the code rely on.

The commands assume the environment from the root README ("Run without Docker"), run from the repository root.

## Rebuild the raw snapshot (A1-A3)

Only needed to refresh the snapshot. A fresh clone already has the data.

```
python corpus/fetch_docs.py                  # A1: doc pages
python corpus/fetch_source.py                # A2: pinned source + tests, writes code_manifest.csv
python corpus/check_raw.py
python corpus/fetch_stackexchange.py run 10  # A3: Stack Exchange answers
python corpus/check_stackexchange.py
```

Existing files are skipped (`--force` refetches). Stack Exchange responses are cached in `data/raw/stackexchange/api_cache/` (gitignored), so a rerun only spends API quota on new requests (300 per day without a key).

## Chunks (A4)

```
python corpus/build_chunks.py    # writes data/chunks/chunks.jsonl (gitignored, about 5 s)
python corpus/check_chunks.py
```

`build_chunks.py` splits `data/raw/` into 10,559 chunks of at most 1,500 characters. No chunk crosses a section, function or answer:

- Docs: one chunk per section, `url` links to the section anchor. A definition-list entry (a `<dt>` term and its `<dd>` description) stays in one chunk when it fits; a longer one is split and every later chunk starts with the term line again. The link-only "See Also" sections of PostgreSQL reference pages are skipped.
- Code: C files by top-level function with the comment above it, test files by test group, READMEs by heading. `url` is a GitHub permalink to the exact lines at the pinned commit.
- Stack Exchange: the answers in `stackexchange_ids.csv`, split by paragraph when long. Each chunk keeps its author, license and question id.

With the bge-base-en-v1.5 tokenizer, 2.3% of the passages (mostly code) are longer than the 512-token limit of the embedder and the reranker, which see only their first 512 tokens. BM25 indexes the full text, and the app and the verifier pass the full chunk text to the LLM. The output is the same on every run, so chunk ids are stable; re-splitting a section renumbers its later chunks, so compare chunks by URL across corpus versions.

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

## Index and retriever (A5)

```
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU wheel, before requirements.txt
python corpus/build_index.py        # writes data/index/ (gitignored), about 32 to 40 min on CPU
python corpus/check_index.py
python corpus/sample_retrieval.py [--filter] [--index DIR]   # top 5 for the queries in sample_queries.txt
```

`build_index.py` embeds every chunk (title, section and symbols, then the text) and writes `data/index/embeddings.npy` (one L2-normalized float32 row of 768 per chunk, in chunk order) and `meta.json` (the chunks sha256 and chunk id hash, `embeddings_sha256`, `format_sha256` of the passage format and query instruction, model and revision, library versions). Usually there is no need to build it: with an index URL set, `prepare_data.py` downloads the published index (see "Publishing the index").

| Role | Model | Pinned revision |
|---|---|---|
| Embeddings | `BAAI/bge-base-en-v1.5` | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` |
| Reranker (default) | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` |
| Reranker (option) | `BAAI/bge-reranker-base` | `2cfc18c9415c912f9d8155881c133215df768a70` |

`RERANK_MODEL` picks the reranker (`none` returns the fused order). MiniLM is the default because it is 5 to 7 times faster (about 1.2 s per search on 4 CPU threads) and bge-reranker-base did not give a clearly better top 5 on the sample queries. That choice was made on sample queries, not on the evaluation set.

`hybrid_retriever.py`: `HybridRetriever.from_file(chunks_path)` loads the index from `data/index/` next to `data/chunks/`, and `search(query, k=6, system=None, version=None)`:

1. applies the filters before any cut. `system` is `postgresql` or `sqlite` (chunks tagged `both` match either). `version` is 13, 15 or 17 (int or string) and keeps only that version's PostgreSQL docs and code; Stack Exchange answers and SQLite chunks are not filtered by it. `None` or `""` means no filter; any other value raises `ValueError`.
2. takes the BM25 top 50 and the dense top 50 and fuses them with reciprocal rank fusion (k = 60).
3. collapses PostgreSQL versions: a doc or code text that is identical in 13, 15 and 17 becomes one candidate. It keeps the version the query names (`PostgreSQL 13`, `PG17`; a bare `v13` does not count), else the newest. A version in the query is a preference, not a filter; a caller that knows the version passes `version=`.
4. reranks the top 30 with the cross-encoder and returns the top k.

Each hit is the chunk plus `retrieval_score` (reranker logit), `bm25_rank`, `dense_rank` and `versions`: every version with the same text on the same page or file, as `[{"version", "chunk_id"}]` from oldest to newest (`[]` for Stack Exchange), so a citation or a scorer can match any of them. The answer pipeline (`app/pipeline.py`) passes `version=` when the PostgreSQL version is known, as for evaluation items pinned to 13, 15 or 17.

The retriever refuses an index whose `meta.json` does not match the chunks, the model revision, the passage format or the bytes of `embeddings.npy` (`StaleIndexError`, "rebuild with corpus/build_index.py"), so a mismatched index is never used. `check_index.py` checks the index against the chunks and the pins, that each of these mismatches is refused, that no held-out answer is indexed, and the filters and the version collapse.

## Data preparation for Docker (A6)

`prepare_data.py` prepares everything the app reads. The `Dockerfile` runs it at image build and, unless `SKIP_PREPARE=1`, at every start. Each step does work only when its output is missing or out of date:

1. raw: `check_raw.py` and `check_stackexchange.py` must pass. `data/raw/` is never fetched at run time; if it is missing or altered, the script stops.
2. chunks: builds them, runs `check_chunks.py`, and writes `$DATA_DIR/chunks/chunks.jsonl` only if the check passes and the file differs.
3. models: loads the embedder and the reranker at their pinned revisions from the Hugging Face cache, downloading a missing one.
4. index: `load_index` must accept `$DATA_DIR/index/`. Otherwise it downloads the published index when an index URL is set, verifies it against the chunks before it replaces anything, and with `INDEX_DOWNLOAD_ONLY=1` exits 1 instead of building.

| Variable | Default | Meaning |
|---|---|---|
| `DATA_DIR` (or `--data-dir`) | `data/` in the repository | holds `chunks/` and `index/`. A volume must not be mounted over the repository's `data/`, which would hide `data/raw/` |
| `CHUNKS_PATH` | unset | the app's chunks file; if set it must be `$DATA_DIR/chunks/chunks.jsonl`, otherwise the script stops |
| `HF_HOME` | `~/.cache/huggingface` | the model cache |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | or `BAAI/bge-reranker-base` or `none`; give the app the same value |
| `INDEX_URL` (or `--index-url`) | unset | base URL serving `meta.json` and `embeddings.npy` |
| `INDEX_META_URL`, `INDEX_EMBEDDINGS_URL` | unset | the two file URLs instead of `INDEX_URL` (both or neither) |
| `INDEX_TOKEN` | unset | sent as `Authorization: Bearer <token>` to the two URLs only; never printed |
| `INDEX_META_SHA256` | unset | the expected sha256 of `meta.json`; another `meta.json` is refused |
| `INDEX_DOWNLOAD_ONLY` (or `--index-download-only`) | `0` | `1`: never build the index here |

Exit status: 0 ready, 1 failed (the last line is `prepare_data: FAILED: <reason>`), and with `--check-only` 2 if a step would do work. `check_prepare.py` tests these cases (stale, truncated or missing index, altered raw data, a failing chunk check, model cache states, the index download) with the index build replaced by a stub; `--no-network` skips the one case that downloads a model.

## Publishing the index

The image does not build the index: it downloads the one published for the current chunks (chunks sha256 `9dd51da30c111582034f1e63164faf260dd76f3137ab6956e7b459c9090b97b6`, 10,559 rows), and `load_index` refuses it if it does not belong to them.

| File | Bytes | sha256 |
|---|---|---|
| `meta.json` | 1,062 | `c4bf86eabaada0677f0a0fbc9780eb991b51b62498cb7b862c7df8aaeabe565e` |
| `embeddings.npy` | 32,437,376 | `c852bbca32e315e6f17c9668a01b43b3b7724ccd3422f3113027ef35ba788be2` |

The same two files are in the GCS prefix the `Dockerfile` uses (`INDEX_URL=https://storage.googleapis.com/euphoric-loop-516021-j8-rag-index/index-9dd51da30c11`) and in the GitHub release `index-9dd51da30c11`. To check a download from an empty data dir without building:

```
D=$(mktemp -d)
DATA_DIR=$D CHUNKS_PATH=$D/chunks/chunks.jsonl INDEX_DOWNLOAD_ONLY=1 \
INDEX_URL=https://storage.googleapis.com/euphoric-loop-516021-j8-rag-index/index-9dd51da30c11 \
INDEX_META_SHA256=c4bf86eabaada0677f0a0fbc9780eb991b51b62498cb7b862c7df8aaeabe565e \
python corpus/prepare_data.py
```

After a new chunks build, build the index, upload both files under a new prefix and release tag named after the first 12 characters of the new chunks sha256, and update `INDEX_URL` and `INDEX_META_SHA256` in the `Dockerfile` (and the GCS URL in the root README). The evaluation is frozen on the current chunks.

## Sources and licenses

| Part | Source | Pin | License |
|---|---|---|---|
| PostgreSQL docs 13 / 15 / 17 | postgresql.org/docs/&lt;ver&gt;/, one HTML page per URL | live page, fetch time in the ingest log | PostgreSQL License |
| PostgreSQL source | github.com/postgres/postgres | REL_17_12 `702b3dc`, REL_15_20 `6a84c51`, REL_13_23 `89df812` (13 is end of life; 13.23 is its final release) | PostgreSQL License |
| SQLite docs | sqlite.org, one HTML page per URL | live page (3.54.1 at fetch time) | Public domain |
| SQLite source + tests | github.com/sqlite/sqlite | version-3.54.1, git `5752022`, Fossil check-in `555e07ef` | Public domain |
| Q&amp;A | Stack Overflow and DBA Stack Exchange, API v2.3 | answer id + fetch time | CC BY-SA 2.5 / 3.0 / 4.0, per answer from the API's `content_license` |

Every doc and code file has its URL in `sources.csv`. Every code file has its commit and sha256 (plus top-level function names for .c files) in `code_manifest.csv`. Every answer stores its answer URL, author name and profile URL, license, score, accepted flag, creation and last-edit dates, and question id.

Differences from the plan: PostgreSQL publishes no HTML tarball, so docs are fetched per page from the live site (the URL names the major version, the page shows its latest minor release). The Stack Exchange Data Explorer returned 403 and the data dump needs a separate agreement, so answers come from the API. The plan targeted about 5,000 answers; every answer with score >= 1 to a question tagged `postgresql` or `sqlite` plus a transaction tag gave 3,270.

## Answers to index

`stackexchange_ids.csv` is the curated list of Stack Exchange answers to index (2,925 of the 3,270 collected), maintained by role C. Edit it by hand: `export_stackexchange_ids.py` wrote the first version and now refuses to overwrite it. Left out are answers about another database that were tagged with the wrong system, evaluation questions and their near-duplicates, and the trap-set hold-out (`stackexchange_holdout_ids.csv`). The final evaluation hold-out list, `eval/eval_holdout_ids.csv`, is wider: its questions cover 251 collected answers, none of them indexed (these are the 103 trap hold-outs, the 2 answers to Stack Overflow question 13531115, a near-duplicate of held-out question 2775595, and 146 of the 240 answers removed in the earlier curation).

`data/raw/stackexchange/answers.jsonl` keeps all 3,270 answers as collected. `check_stackexchange.py` checks that every listed answer exists and that no held-out answer, held-out question or near-duplicate question is in the list.

## EDA (A7)

```
python corpus/eda.py     # needs data/chunks/chunks.jsonl, writes corpus/eda/
```

PNG export uses kaleido, which needs a Chromium; if it finds none, set `BROWSER_PATH=/path/to/chrome`. Outputs in `corpus/eda/`: `eda_tables.md` and four plotly figures, each as a PNG for the report and an interactive HTML (`chunks_by_source_system`, `chunk_length_hist`, `se_score_distribution`, `chunks_per_pg_version`). The script asserts the totals from the checks (10,559 chunks, 256 raw files, 2,925 indexed answers, 251 held out) and gives the same bytes on every run on one machine.

## Checks

| Script | Checks |
|---|---|
| `check_raw.py` | every source in `sources.csv` has its file or a logged failure; every doc page matches its ingest log size and sha256; every code file matches `code_manifest.csv`; no extra files in `data/raw/docs/` and `data/raw/code/` |
| `check_stackexchange.py` | the curated list against `answers.jsonl` and the hold-outs (see above) |
| `check_chunks.py` | every code line and function is in a chunk and matches the raw file; every doc anchor exists; no See Also or diagram-label chunks; no definition term split from its description; the `sql-vacuum.html` Notes chunk states that VACUUM cannot run in a transaction block; the index holds exactly the answers in `stackexchange_ids.csv` |
| `check_index.py` | the index against the chunks and the pins, refusal of altered indexes, no held-out answer indexed, the filters and the version collapse |
| `check_prepare.py` | `prepare_data.py` in each start-up case (see A6) |

Run `check_raw.py`, `check_stackexchange.py` and `check_chunks.py` after any change to `data/` or to the scripts that read it.
