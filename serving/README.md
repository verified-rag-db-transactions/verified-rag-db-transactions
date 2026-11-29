# serving/: self-hosted LLM (task D2)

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
| `SEED` | `0` | fixed for reproducible eval runs |
| `PORT` | `8080` | Cloud Run sets this |
| `VLLM_API_KEY` | unset | when set, clients must send `Authorization: Bearer <key>` |

Any extra vLLM flag can be appended as container args, e.g. `docker run ... rag-llm --enable-prefix-caching`.

## Client example

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="EMPTY")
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
| API key | required; ask Peihan. Never commit it. |

```bash
# Build on Cloud Build (~25 min) and deploy; ends with the smoke test
PROJECT_ID=euphoric-loop-516021-j8 REGION=europe-west1 VLLM_API_KEY=... serving/deploy.sh

# Redeploy the last image (e.g. to rotate the key) without rebuilding
SKIP_BUILD=1 PROJECT_ID=... REGION=europe-west1 VLLM_API_KEY=<new key> serving/deploy.sh

# Demo day (D8): keep one GPU warm, then check it; set back to 0 afterwards
SKIP_BUILD=1 MIN_INSTANCES=1 PROJECT_ID=... REGION=europe-west1 VLLM_API_KEY=... serving/deploy.sh
VLLM_API_KEY=... python serving/smoke_test.py --url https://rag-llm-842332293922.europe-west1.run.app
```

**Cold start.** After ~15 min idle the service scales to zero. The first deploy took ~11 min to become
ready, mostly pulling the 25 GB image, so a request after idle can wait several minutes. Use a client
timeout of at least 900 s. Warm requests take about 1-2 s.

**Cost.** A running instance costs roughly $1.4/hour (L4 ~$0.67 + 8 vCPU ~$0.52 + 32 GiB ~$0.23, Tier 1
list prices) and nothing while scaled to zero, so the $40 budget covers about 28 GPU-hours. The billing
account has a budget alert at 50 / 90 / 100 % of $40.

**First smoke test (2026-11-29):** `/health` 200, `/v1/models` serves `qwen2.5-7b-instruct`, and the test
prompt returned "The default transaction isolation level in PostgreSQL is Read Committed." (45 prompt +
13 completion tokens, 0.98 s warm). Requests without the key get 401.
