# serving/: self-hosted LLM (tasks D2, D3)

Runs **Qwen2.5-7B-Instruct** with [vLLM](https://github.com/vllm-project/vllm) in Docker and exposes an
OpenAI-compatible API. No external LLM API is used, which the course requires.

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness check; Cloud Run uses it for the startup probe |
| `GET /v1/models` | lists `qwen2.5-7b-instruct` |
| `POST /v1/chat/completions` | generation; the response includes `usage` token counts for D5 logging |

## Requirements

- An NVIDIA GPU with at least 24 GB memory (L4, A10G, RTX 4090/3090, A100), plus the NVIDIA Container Toolkit.
- About 30 GB of disk for the image with baked weights.
- It does not run on Apple Silicon or CPU-only machines. Develop the app against the deployed endpoint, or
  point `LLM_BASE_URL` at any other OpenAI-compatible server (e.g. Ollama) for UI work.

## Build and run

```bash
# Weights baked into the image (recommended for Cloud Run: faster cold start)
docker build -t rag-llm serving/

# Run on a local GPU
docker run --gpus all -p 8080:8080 rag-llm

# Check it (another terminal); first start takes 1-3 min while weights load
python serving/smoke_test.py
```

Use `--build-arg BAKE_MODEL=0` for a small image that downloads weights at startup. When you use it,
mount a cache so restarts skip the download: `-v ~/.cache/huggingface:/models/hf`.

## Configuration

These are environment variables, overridden with `docker run -e` or Cloud Run `--set-env-vars`.

| Variable | Default | Notes |
|---|---|---|
| `MODEL` | `Qwen/Qwen2.5-7B-Instruct` | build arg too; must match the baked weights |
| `MODEL_REVISION` | `a09a354…` | pinned Hugging Face commit; build arg too |
| `SERVED_MODEL_NAME` | `qwen2.5-7b-instruct` | the `model` field clients send |
| `MAX_MODEL_LEN` | `8192` | context window; enough for question + reranked passages + answer |
| `GPU_MEMORY_UTILIZATION` | `0.90` | weights take ~15 GB in bf16; the rest is KV cache |
| `SEED` | `0` | fixed seed; with temperature 0 decoding is greedy, but outputs are not guaranteed bit-identical under concurrent load (continuous batching) |
| `PORT` | `8080` | Cloud Run sets this |
| `VLLM_API_KEY` | unset | when set, clients must send `Authorization: Bearer <key>`; on Cloud Run it comes from Secret Manager |
| `HF_HUB_OFFLINE` | `1` with baked weights | no Hugging Face calls at startup |

Any extra vLLM flag can be appended as container args, e.g. `docker run ... rag-llm --enable-prefix-caching`.

## Client example

```python
import os
from openai import OpenAI

# Deployed endpoint (or http://localhost:8080/v1 for a local container started without a key)
client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["VLLM_API_KEY"], timeout=900)
r = client.chat.completions.create(
    model="qwen2.5-7b-instruct",
    messages=[{"role": "user", "content": "What does SAVEPOINT do in SQLite?"}],
    temperature=0,
)
print(r.choices[0].message.content, r.usage)
```

## Deployment (Cloud Run, task D3)

| | |
|---|---|
| Endpoint | `https://rag-llm-842332293922.europe-west1.run.app/v1` |
| Project / region | `euphoric-loop-516021-j8` / `europe-west1` |
| Hardware | 1x NVIDIA L4 (24 GB), 8 vCPU, 32 GiB, no zonal redundancy |
| Scaling | `min-instances=0` (scale to zero), `max-instances=1`, concurrency 16 |
| API key | required; stored in Secret Manager (`vllm-api-key`); ask Peihan. Never commit it. |
| Request timeout | 900 s, so a request that waits through a cold start is not cut off |

```bash
# Build on Cloud Build (~25 min) and deploy; ends with the smoke test. REGION defaults to europe-west1.
PROJECT_ID=euphoric-loop-516021-j8 VLLM_API_KEY=... serving/deploy.sh

# Redeploy the last image without rebuilding; a new VLLM_API_KEY rotates the key
SKIP_BUILD=1 PROJECT_ID=euphoric-loop-516021-j8 VLLM_API_KEY=<new key> serving/deploy.sh
```

The Artifact Registry repo keeps only the two newest images (`ar-cleanup-policy.json`), since each is ~25 GB.

**Cold start.** After ~10 min idle the service scales to zero. The first deploy took ~11 min to become
ready, mostly pulling the 25 GB image, so a request after idle can wait several minutes. Use a client
timeout of at least 900 s. Warm requests take about 1-2 s.

**Cost.** A running instance costs roughly $1.42/hour (L4 ~$0.67 + 8 vCPU ~$0.52 + 32 GiB ~$0.23, Tier 1
list prices) and nothing while scaled to zero. The project runs on a $50 course credit, about 35 GPU-hours.
The billing account also has a budget alert at 50 / 90 / 100 % of $40. **The alert only emails; it does not
stop spending.**

## Warm windows for the demo and grading (D8)

Latency is graded, and a cold start takes minutes, so the endpoint must be warm whenever someone
outside the team uses it. Keeping it warm all the time would cost about **$34/day** (24 h x $1.42),
which is most of the $50 credit in one day. So we keep it warm only for known windows:

| Window | Warm hours | Cost |
|---|---|---|
| Rehearsal (S4) | ~2 h | ~$3 |
| Demo day, Mon Dec 7: 30 min before the session to the end | ~4 h | ~$6 |
| Grading window, if the TAs give us one | per day | ~$34/day |

```bash
G=/opt/homebrew/share/google-cloud-sdk/bin/gcloud   # or just gcloud if it is on PATH
# Start of a window: keep one instance of the LLM and of the public page up
# (the GPU takes a few minutes to become ready), then check it
$G run services update rag-llm --region europe-west1 --min-instances 1
$G run services update rag-app --region europe-west1 --min-instances 1
VLLM_API_KEY=... python serving/smoke_test.py --url https://rag-llm-842332293922.europe-west1.run.app

# End of the window: back to scale-to-zero (stops the ~$1.42/h)
$G run services update rag-llm --region europe-west1 --min-instances 0
$G run services update rag-app --region europe-west1 --min-instances 0
```

**Grader access.** The run.app URL of `rag-llm` returns 401 without the key. The endpoint link in the
submission is the public page `rag-app` (`app/README.md`), a separate CPU-only Cloud Run service that reads
the key from Secret Manager on the server side, so graders need no key.

**First smoke test (2026-11-29):** `/health` 200, `/v1/models` serves `qwen2.5-7b-instruct`, and the test
prompt returned "The default transaction isolation level in PostgreSQL is Read Committed." (45 prompt +
13 completion tokens, 0.98 s warm). Requests without the key get 401.
