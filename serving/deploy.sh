#!/usr/bin/env bash
# Builds the LLM image on Cloud Build and deploys it to Cloud Run on an
# NVIDIA L4 with scale-to-zero (task D3). Safe to re-run.
#
#   PROJECT_ID=my-project REGION=us-central1 VLLM_API_KEY=... serving/deploy.sh
#
# Optional:
#   SKIP_BUILD=1         redeploy the last pushed image without rebuilding
#   MIN_INSTANCES=1      keep one GPU warm (demo day, D8); 0 = scale to zero
#   TAG=...              image tag (default: current git short sha)
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-rag-llm}"
REPO="${REPO:-rag}"
MIN_INSTANCES="${MIN_INSTANCES:-0}"
TAG="${TAG:-$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M)}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:${TAG}"
HERE="$(cd "$(dirname "$0")" && pwd)"

if [[ -z "${VLLM_API_KEY:-}" ]]; then
  echo "VLLM_API_KEY is not set. The endpoint is public, so set a key to stop" >&2
  echo "strangers from spending our GPU budget, e.g.:" >&2
  echo "  export VLLM_API_KEY=\$(openssl rand -hex 24)" >&2
  exit 1
fi

gcloud config set project "$PROJECT_ID" >/dev/null

echo "==> Enabling APIs"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com

if ! gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1; then
  echo "==> Creating Artifact Registry repo $REPO in $REGION"
  gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION"
fi

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  echo "==> Building $IMAGE on Cloud Build (~20-30 min; weights are baked in)"
  gcloud builds submit "$HERE" --config "$HERE/cloudbuild.yaml" \
    --region "$REGION" --substitutions "_IMAGE=$IMAGE"
else
  IMAGE="$(gcloud artifacts docker images list "${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}" \
    --sort-by=~UPDATE_TIME --limit 1 --format 'value(format("{}@{}", package, version))')"
  echo "==> Skipping build, redeploying $IMAGE"
fi

echo "==> Deploying $SERVICE (L4, min-instances=$MIN_INSTANCES)"
# vLLM needs 1-3 min to load weights; the startup probe waits up to 10 min on
# /health so Cloud Run does not send traffic before the model is ready.
gcloud run deploy "$SERVICE" \
  --image "$IMAGE" \
  --region "$REGION" \
  --gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy \
  --cpu 8 --memory 32Gi --no-cpu-throttling \
  --min-instances "$MIN_INSTANCES" --max-instances 1 \
  --concurrency 16 --timeout 600 \
  --port 8080 \
  --startup-probe "httpGet.path=/health,httpGet.port=8080,initialDelaySeconds=0,periodSeconds=10,timeoutSeconds=5,failureThreshold=60" \
  --set-env-vars "VLLM_API_KEY=${VLLM_API_KEY}" \
  --allow-unauthenticated

URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')"
echo "==> Deployed: $URL"
echo "==> Smoke test (a cold start can take a few minutes)"
VLLM_API_KEY="$VLLM_API_KEY" python3 "$HERE/smoke_test.py" --url "$URL" --timeout 900
