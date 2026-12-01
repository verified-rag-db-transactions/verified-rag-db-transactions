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

```bash
pip install -r app/requirements.txt
python corpus/build_chunks.py           # A4, writes data/chunks/chunks.jsonl
export VLLM_API_KEY=...                 # ask Peihan; never commit it
streamlit run app/streamlit_app.py
```

The first question after the endpoint has been idle can take a few minutes while the GPU starts.
Click **Check endpoint** in the sidebar to start it ahead of time.

| Variable | Default |
|---|---|
| `VLLM_API_KEY` | required |
| `LLM_BASE_URL` | the Cloud Run endpoint |
| `CHUNKS_PATH` | `data/chunks/chunks.jsonl` |
| `QUERY_LOG` | `app/logs/queries.jsonl` (gitignored) |

## Placeholders until A5 / B land

- `retrieval.py` is plain BM25 over the A4 chunks, standing in for the hybrid index (A5). Anything with
  `search(query, k, system) -> list[chunk]` can replace it.
- `pipeline.py` is plain retrieve -> answer, standing in for B's pipeline (B1/B2). The front end only uses
  the return shape of `answer()`:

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
mode and model, the question, the system filter and k, and the cited chunk ids and any invalid citation numbers. It also has the
prompt / completion / total tokens, `retrieval_s`, `llm_s`, `total_s`, `gpu_s` and `est_cost_usd`,
`cold_start_suspected` (the LLM call took more than 30 s), and the error if the query failed.

- **GPU-seconds** = wall-clock time of the LLM request. The server has one L4 per instance, so this
  is the time the query held the GPU. It is an upper bound when requests overlap.
- **Cost** = GPU-seconds x $1.4/hour (the instance price). Idle time before scale-to-zero is not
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

First run with the real chunks (BM25, k=6, warm endpoint, 3 questions): median 9.0 s end to end,
~930 prompt + ~130 completion tokens, about $0.003 per query.

## Public deployment (demo and grading)

**https://rag-app-842332293922.europe-west1.run.app** is the link for the submission. Anyone can open it
and ask questions without a key: the page runs on its own CPU-only Cloud Run service (`rag-app`) and reads
the LLM key from Secret Manager on the server side. The LLM endpoint itself stays key-protected.

| | |
|---|---|
| Service | `rag-app`, europe-west1, 1 vCPU / 2 GiB, max 1 instance, session affinity |
| Cost guard | 30 questions per browser session (`MAX_QUERIES_PER_SESSION`); the GPU behind it is max 1 instance |
| Chunks | baked into the image from `CHUNKS_PATH` at deploy time |

```bash
# Needs serving/deploy.sh to have run once (it creates the vllm-api-key secret)
PROJECT_ID=euphoric-loop-516021-j8 CHUNKS_PATH=data/chunks/chunks.jsonl app/deploy_app.sh
```

The page is cheap, but every question wakes the GPU (~$1.42/h while up). For the demo, warm both:
`serving/README.md` has the min-instances commands for `rag-llm`; for the page, rerun with `MIN_INSTANCES=1`.

## Tests

```bash
python -m pytest app/        # offline: no LLM or index needed
```
