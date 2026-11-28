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
| `MODEL_REVISION` | `main` | set to a commit sha before the final eval for reproducibility |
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

## Next steps

- D3: push the image to Artifact Registry and deploy on Cloud Run with an L4 GPU and scale-to-zero.
- D8: run `smoke_test.py --url <public url>` on the morning of the demo.
