#!/usr/bin/env bash
# Builds the app image (Dockerfile at the repository root, D6) on Cloud Build and deploys it as a
# public, CPU-only Cloud Run service. The page holds the LLM key on the server side, so graders
# just open the URL. Safe to re-run.
#
#   PROJECT_ID=euphoric-loop-516021-j8 serving/deploy.sh      # first: the LLM + its key secret
#   PROJECT_ID=euphoric-loop-516021-j8 app/deploy_app.sh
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
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${TAG:-$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M)}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:${TAG}"

gcloud config set project "$PROJECT_ID" >/dev/null
gcloud secrets describe "$SECRET" >/dev/null || { echo "Secret $SECRET missing; run serving/deploy.sh first" >&2; exit 1; }
LLM_URL="$(gcloud run services describe "$LLM_SERVICE" --region "$REGION" --format 'value(status.url)')/v1"

# The upload skips what .gitignore lists (data/chunks/, data/index/, venvs): the build makes the
# chunks and downloads the verified index itself (corpus/prepare_data.py in the Dockerfile).
echo "==> Building $IMAGE on Cloud Build (~10 min)"
gcloud builds submit "$ROOT" --region "$REGION" --tag "$IMAGE" \
  --machine-type e2-highcpu-8 --timeout 3600s

echo "==> Deploying $SERVICE (public, CPU only, max 1 instance, $MAX_Q questions per session)"
# 4 vCPU / 4 GiB: the hybrid retriever embeds the query and reranks 30 passages on CPU, and holds
# torch, two models and the index in memory. Streamlit keeps a websocket open per browser tab:
# session affinity keeps a tab on one instance, and --timeout 3600 lets the socket live up to an
# hour (it reconnects after). SKIP_PREPARE=1 skips the start-time prepare_data.py check (~60 s on
# Cloud Run): the image was verified at build, and load_index re-checks the index when the
# retriever loads. The startup probe allows for Streamlit's start.
gcloud run deploy "$SERVICE" \
  --image "$IMAGE" \
  --region "$REGION" \
  --cpu 4 --memory 4Gi \
  --min-instances "$MIN_INSTANCES" --max-instances 1 \
  --concurrency 80 --timeout 3600 --session-affinity \
  --port 8080 \
  --startup-probe "tcpSocket.port=8080,initialDelaySeconds=0,periodSeconds=5,timeoutSeconds=5,failureThreshold=36" \
  --set-env-vars "LLM_BASE_URL=${LLM_URL},MAX_QUERIES_PER_SESSION=${MAX_Q},SKIP_PREPARE=1" \
  --set-secrets "VLLM_API_KEY=${SECRET}:latest" \
  --allow-unauthenticated

URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')"
echo "==> Public front end: $URL"
