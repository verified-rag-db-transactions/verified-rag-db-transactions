#!/usr/bin/env bash
# Starts vLLM's OpenAI-compatible server. Every setting comes from an
# environment variable so the same image runs locally and on Cloud Run.
# Cloud Run sets PORT; set VLLM_API_KEY to require "Authorization: Bearer <key>".
# Extra vLLM flags can be passed as container args.
set -euo pipefail

exec vllm serve "${MODEL}" \
  --revision "${MODEL_REVISION}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host 0.0.0.0 \
  --port "${PORT:-8080}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --seed "${SEED}" \
  --dtype auto \
  "$@"
