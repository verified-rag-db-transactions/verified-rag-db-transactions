#!/usr/bin/env bash
# Builds the Streamlit front end and deploys it as a public, CPU-only Cloud Run
# service. The page holds the LLM key on the server side, so graders just open
# the URL. Safe to re-run.
#
#   PROJECT_ID=euphoric-loop-516021-j8 serving/deploy.sh      # first: the LLM + its key secret
#   PROJECT_ID=euphoric-loop-516021-j8 CHUNKS_PATH=data/chunks/chunks.jsonl app/deploy_app.sh
#
# Optional: REGION (default europe-west1), MAX_QUERIES_PER_SESSION (default 30),
# MIN_INSTANCES (default 0; 1 during the demo so the page itself is warm).
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-europe-west1}"
SERVICE="${SERVICE:-rag-app}"
REPO="${REPO:-rag}"
SECRET="${SECRET:-vllm-api-key}"
LLM_SERVICE="${LLM_SERVICE:-rag-llm}"
MAX_Q="${MAX_QUERIES_PER_SESSION:-30}"
MIN_INSTANCES="${MIN_INSTANCES:-0}"
HERE="$(cd "$(dirname "$0")" && pwd)"
CHUNKS_PATH="${CHUNKS_PATH:-$HERE/../data/chunks/chunks.jsonl}"
TAG="${TAG:-$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M)}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:${TAG}"

[[ -s "$CHUNKS_PATH" ]] || { echo "No chunks at $CHUNKS_PATH; run python corpus/build_chunks.py or set CHUNKS_PATH" >&2; exit 1; }
gcloud config set project "$PROJECT_ID" >/dev/null
gcloud secrets describe "$SECRET" >/dev/null || { echo "Secret $SECRET missing; run serving/deploy.sh first" >&2; exit 1; }
LLM_URL="$(gcloud run services describe "$LLM_SERVICE" --region "$REGION" --format 'value(status.url)')/v1"

echo "==> Staging build context ($(wc -l < "$CHUNKS_PATH" | tr -d ' ') chunks)"
CTX="$(mktemp -d)"
trap 'rm -rf "$CTX"' EXIT
mkdir -p "$CTX/app" "$CTX/data/chunks"
cp "$HERE"/*.py "$HERE/requirements.txt" "$CTX/app/"
cp "$HERE/Dockerfile" "$CTX/Dockerfile"
cp "$CHUNKS_PATH" "$CTX/data/chunks/chunks.jsonl"

echo "==> Building $IMAGE"
gcloud builds submit "$CTX" --region "$REGION" --tag "$IMAGE"

echo "==> Deploying $SERVICE (public, CPU only, max 1 instance, $MAX_Q questions per session)"
# Streamlit keeps a websocket open per browser tab: session affinity keeps a tab on
# one instance, and --timeout 3600 lets the socket live up to an hour (it reconnects after).
gcloud run deploy "$SERVICE" \
  --image "$IMAGE" \
  --region "$REGION" \
  --cpu 1 --memory 2Gi \
  --min-instances "$MIN_INSTANCES" --max-instances 1 \
  --concurrency 80 --timeout 3600 --session-affinity \
  --port 8080 \
  --set-env-vars "LLM_BASE_URL=${LLM_URL},MAX_QUERIES_PER_SESSION=${MAX_Q}" \
  --set-secrets "VLLM_API_KEY=${SECRET}:latest" \
  --allow-unauthenticated

URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')"
echo "==> Public front end: $URL"
