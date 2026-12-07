# Verified RAG for PostgreSQL and SQLite transactions

CS 6120 Natural Language Processing, Fall 2026, final project. Team: Nguyen Ha, Ngoc (Norah) Hoang, Quanxing Lu, Peihan Wang.

An assistant that answers questions about transactions in PostgreSQL 13, 15 and 17 and SQLite. It answers only from the
PostgreSQL and SQLite manuals, their source code and Stack Overflow / DBA Stack Exchange answers. Every claim cites its source with a
clickable link to the doc section, the exact source lines on GitHub, or the answer. The generator is Qwen2.5-7B-Instruct,
self-hosted with vLLM on a Cloud Run L4 GPU. No external LLM API is used.

**Live demo: https://rag-app-842332293922.europe-west1.run.app**. No key is needed. The first question after
about 10 minutes idle waits about 3 minutes for the GPU to start.

## Run it with Docker

To try the system, use the live demo above: it needs no key. To run it yourself you need Docker (about 4 GB of
free disk space) and an LLM server. Either ask us for the key of ours (`VLLM_API_KEY`; it is not in this
repository or the report), or run your own and point `LLM_BASE_URL` at it (below).

```bash
git clone https://github.com/verified-rag-db-transactions/verified-rag-db-transactions.git
cd verified-rag-db-transactions
export VLLM_API_KEY=...
./docker_run.sh                 # builds the image, then serves the app at http://localhost:8501
```

The script runs these two commands, which you can also run yourself:

```bash
docker build -t verified-rag-app .
docker run --rm -it -p 8501:8080 -e VLLM_API_KEY verified-rag-app
```

What happens:

- **`docker build`** takes about 4 to 10 minutes the first time. It runs `corpus/prepare_data.py`, which does four things:
  1. Checks the committed raw snapshot in `data/raw/`.
  2. Builds the 10,559 chunks from it.
  3. Downloads the two pinned retrieval models (bge-base-en-v1.5 and the MiniLM cross-encoder).
  4. Downloads the published hybrid index and verifies it against the chunks.
- **`docker run`** runs the same script again. This time it only verifies, offline, in about 30 s. Then Streamlit starts.
  Loading the retriever takes about 30 s more before the page accepts questions.
- **Your first question** waits about 3 minutes if the GPU server has been idle.

You can run the LLM yourself instead of using ours, on a machine with an NVIDIA GPU of at least 24 GB:

1. Start the server from `serving/` (see `serving/README.md`):
   `docker build -t rag-llm serving/ && docker run --gpus all -p 8080:8080 rag-llm`
2. Point the app at it:
   `LLM_BASE_URL=http://host.docker.internal:8080/v1 VLLM_API_KEY=any ./docker_run.sh`

   Any key works, because that server was started without one.

## Repository layout

| Path | What | Role | Details |
|---|---|---|---|
| `data/raw/` | Frozen snapshot of all sources (docs, code at release tags, Stack Exchange answers with authors and licenses) | A | `data/LICENSE` |
| `corpus/` | Collection (A1–A3), chunking (A4), hybrid index and retriever (A5), data preparation for Docker (A6), EDA (A7) | A | `corpus/README.md` |
| `app/` | Streamlit front end with clickable citations (D4), answer pipeline, per-query log of tokens, latency and cost (D5) | D (+ B) | `app/README.md` |
| `serving/` | vLLM + Qwen2.5-7B-Instruct image and its Cloud Run deployment on an L4 (D2–D3) | D | `serving/README.md` |
| `docs/` | Systems diagram for the report (D7) | D | `docs/README.md` |
| `Dockerfile`, `docker_run.sh` | The app image and the script that runs it (D6) | D | this file |

## Run without Docker

This setup is for development. It needs Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu    # CPU wheel first
pip install -r requirements.txt -r app/requirements.txt
INDEX_URL=https://storage.googleapis.com/euphoric-loop-516021-j8-rag-index/index-9dd51da30c11 \
  python corpus/prepare_data.py                       # chunks, models and index into data/
export VLLM_API_KEY=...
streamlit run app/streamlit_app.py
```

Without `data/index/`, the app falls back to BM25 over the chunks and says so in the sidebar.

## Tests

```bash
python -m pytest app/                 # offline: no LLM, index or models needed
python corpus/check_chunks.py         # chunk checks (A4); more checks in corpus/README.md
VLLM_API_KEY=... python serving/smoke_test.py --url https://rag-llm-842332293922.europe-west1.run.app
```

## Deployment (our Cloud Run setup)

1. **LLM:** `serving/deploy.sh` builds the LLM image on Cloud Build and deploys `rag-llm`: one L4, scale to zero, API key in Secret Manager.
2. **App:** `app/deploy_app.sh` builds this repository's `Dockerfile` and deploys the public page `rag-app`.
3. **Demo day:** keep both services warm with
   `gcloud run services update rag-llm --region europe-west1 --min-instances 1` (and the same for `rag-app`), and set them back to `0` afterwards (`serving/README.md`).

## Licenses

Our code is under the MIT License (`LICENSE`). The files in `data/raw/` keep their original licenses (`data/LICENSE`):

| Source | License |
|---|---|
| PostgreSQL docs and source | PostgreSQL License |
| SQLite | Public domain |
| Stack Exchange answers | CC BY-SA 2.5, 3.0 or 4.0. Each answer's author and license are kept and shown with every citation. |
