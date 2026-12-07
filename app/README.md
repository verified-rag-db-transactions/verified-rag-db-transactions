# app/: Streamlit front end (D4) and per-query log (D5)

Ask a question about PostgreSQL / SQLite transactions and get an answer from our self-hosted
Qwen2.5-7B (see `serving/`). Every `[n]` in the answer links to its source, and each source shows
the passage the model saw:

| Source type | Link goes to | Also shown |
|---|---|---|
| Docs | the manual page, at the section anchor | section path, license |
| Code | GitHub permalink to the exact lines at the pinned release commit | tag, line range |
| Stack Exchange | the answer | author (linked), vote score, accepted, CC BY-SA version |

## Run

With Docker, see the root `README.md` (`./docker_run.sh`). Without Docker:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r app/requirements.txt
INDEX_URL=https://storage.googleapis.com/euphoric-loop-516021-j8-rag-index/index-9dd51da30c11 \
  python corpus/prepare_data.py         # A6: chunks, models and the verified A5 index into data/
export VLLM_API_KEY=...                 # ask Peihan; never commit it
streamlit run app/streamlit_app.py
```

The sidebar switches between **plain** mode (`pipeline.answer`, ~20 s) and **verified** mode
(`verifier.verified_answer` from B2, ~1 to 2 min): a verified answer shows whether every cited claim
passed the checks, and "How it was checked" lists each attempt, its search and each claim's checks.

The app uses the hybrid retriever of A5 (`corpus/hybrid_retriever.py`) when `data/index/` is next to
`data/chunks/`, and plain BM25 over the chunks otherwise (the sidebar says which). With PostgreSQL
selected, the sidebar also filters by version (13, 15, 17).

The first question after the endpoint has been idle can take a few minutes while the GPU starts.
Click **Check endpoint** in the sidebar to start it ahead of time.

| Variable | Default |
|---|---|
| `VLLM_API_KEY` | required |
| `LLM_BASE_URL` | the Cloud Run endpoint |
| `CHUNKS_PATH` | `data/chunks/chunks.jsonl` |
| `QUERY_LOG` | `app/logs/queries.jsonl` (gitignored) |
| `QUERY_LOG_STDOUT` | unset; `1` also prints each log record (set in the image, so Cloud Run keeps them in Cloud Logging) |
| `MAX_QUERIES_PER_SESSION` | `0` (no cap); 30 on the public page |

## Pipeline interface

`retrieval.load_retriever()` returns anything with `search(query, k, system, version) -> list[chunk]`.
`pipeline.py` is plain retrieve -> answer (B's verified pipeline, B1/B2, uses the same output shape).
The front end only uses the return shape of `answer()`:

```python
{
  "answer": "PostgreSQL defaults to Read Committed [1].",
  "citations": [ {**chunk, "n": 1}, ... ],   # sources the answer cites, A4 fields kept
  "invalid_citations": [12],                # cited numbers with no source (shown struck through in red)
  "sources":   [ {**chunk, "n": 1}, ... ],   # everything shown to the LLM
  "usage":   {"prompt_tokens": 946, "completion_tokens": 115},
  "timings": {"retrieval_s": 0.03, "llm_s": 6.97},
}
```

Citations are only read outside code: `a[1]` or a SQL block with `SELECT arr[2]` is not a citation. Use
`pipeline.cited_numbers()` / `pipeline.find_citations()` rather than `pipeline.CITE` on raw text.
`render.py` holds the Markdown helpers (citation links, `$` escaping, code language per file type).

## Per-query log (D5)

Every query appends one JSON line to `QUERY_LOG`. Each record has the timestamp and query id, the
mode and model, the question, the system and version filters and k, and the cited chunk ids and any invalid citation numbers. It also has the
prompt / completion / total tokens, `retrieval_s`, `llm_s`, `total_s`, `gpu_s` and `est_cost_usd`,
`cold_start_suspected`, and the error if the query failed. Verified answers also log
`verification_status`, `retries` and `llm_calls`. A call counts as a suspected cold start when
it took more than 30 s longer than decoding its output explains (completion tokens at 8 tokens/s, below
the L4's 16 to 18), so a long warm answer is not counted but a call that waited minutes for the GPU is.

- **GPU-seconds** = wall-clock time of the LLM request. The server has one L4 per instance, so this
  is the time the query held the GPU. It is an upper bound when requests overlap.
- **Cost** = GPU-seconds x $1.42/hour (the instance price). Idle time before scale-to-zero is not
  included.

```bash
python app/log_summary.py                       # p50/p95 latency (cold starts excluded), tokens, GPU-s, cost/query
python app/log_summary.py --mode plain          # filter by mode, e.g. plain vs verified for the report
```

To log another pipeline (e.g. the eval harness, C4/C6), wrap it:

```python
import telemetry
result = telemetry.logged_answer(my_answer_fn, question, system=None, k=6, mode="verified")
```

12 A5 sample queries (hybrid retriever, k=6, warm endpoint): median 18.3 s end to end (LLM 16.3 s,
retrieval 2.4 s on a laptop CPU), ~1,445 prompt + ~287 completion tokens, about $0.007 per query.

## Public deployment (demo and grading)

**https://rag-app-842332293922.europe-west1.run.app** is the link for the submission. Anyone can open it
and ask questions without a key: the page runs on its own CPU-only Cloud Run service (`rag-app`) and reads
the LLM key from Secret Manager on the server side. The LLM endpoint itself stays key-protected.

| | |
|---|---|
| Service | `rag-app`, europe-west1, 4 vCPU / 4 GiB, max 1 instance, session affinity |
| Cost guard | 30 questions per browser session (`MAX_QUERIES_PER_SESSION`); the GPU behind it is max 1 instance |
| Image | the root `Dockerfile`: chunks, models and the verified index are built into it (A6) |
| Query log | each record also goes to Cloud Logging (`query_log {...}` lines of the `rag-app` service) |
| Start | `SKIP_PREPARE=1`: no start-time `prepare_data.py` check (the image was verified at build; `load_index` re-checks the index on load). `docker run` keeps the check |

```bash
# Needs serving/deploy.sh to have run once (it creates the vllm-api-key secret)
PROJECT_ID=euphoric-loop-516021-j8 app/deploy_app.sh
```

The page is cheap, but every question wakes the GPU (~$1.42/h while up). For the demo, warm both:
`serving/README.md` has the min-instances commands for `rag-llm` and `rag-app` (no rebuild needed).

## Tests

```bash
python -m pytest app/        # offline: no LLM or index needed
```
