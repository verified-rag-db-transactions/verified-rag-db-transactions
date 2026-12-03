#!/usr/bin/env bash
# Build the app image and run it at http://localhost:8501 (D6).
#
#   export VLLM_API_KEY=...           # key of the LLM server
#   ./docker_run.sh
#
# Optional:
#   LLM_BASE_URL=...   another OpenAI-compatible server for Qwen2.5-7B-Instruct, e.g. one started
#                      from serving/ on your own GPU: http://host.docker.internal:8080/v1
#                      (default: our Cloud Run endpoint)
#   PORT=8501          host port
#   IMAGE=...          image name (default verified-rag-app)
#   SKIP_BUILD=1       run the last built image
#
# The first build takes about 5 to 10 min (CPU torch, two retrieval models, the index download).
# The first question after the LLM server has been idle waits about 3 min for its GPU to start.
set -euo pipefail

: "${VLLM_API_KEY:?set VLLM_API_KEY to the key of the LLM server (see README.md)}"
IMAGE="${IMAGE:-verified-rag-app}"
PORT="${PORT:-8501}"
cd "$(dirname "$0")"

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  docker build -t "$IMAGE" .
fi

ENV_FLAGS=(-e VLLM_API_KEY)
[[ -n "${LLM_BASE_URL:-}" ]] && ENV_FLAGS+=(-e LLM_BASE_URL)

echo "==> Starting; open http://localhost:${PORT} once Streamlit prints its URL (Ctrl-C stops it)"
# host.docker.internal lets the container reach an LLM server on this machine (also on Linux).
exec docker run --rm -it -p "${PORT}:8080" --add-host host.docker.internal:host-gateway \
  "${ENV_FLAGS[@]}" "$IMAGE"
