#!/usr/bin/env bash
# Builds the LLM image on Cloud Build and deploys it to Cloud Run on an
# NVIDIA L4 with scale-to-zero (task D3). Safe to re-run.
#
#   PROJECT_ID=euphoric-loop-516021-j8 VLLM_API_KEY=... serving/deploy.sh
#
# Optional:
#   SKIP_BUILD=1         redeploy the last pushed image without rebuilding
#   MIN_INSTANCES=1      keep one GPU warm (demo / grading, ~$34/day); 0 = scale to zero
#   REGION=...           default europe-west1, where our L4 quota is
#   TAG=...              image tag (default: current git short sha)
#
# The API key is stored in Secret Manager (secret "vllm-api-key") and mounted
# into the service, so it is not visible as a plain env var. Passing a new
# VLLM_API_KEY adds a new secret version, which rotates the key.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-europe-west1}"
SERVICE="${SERVICE:-rag-llm}"
REPO="${REPO:-rag}"
SECRET="${SECRET:-vllm-api-key}"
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
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format 'value(projectNumber)')"
RUNTIME_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"

echo "==> Enabling APIs"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  cloudbuild.googleapis.com secretmanager.googleapis.com

if ! gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1; then
  echo "==> Creating Artifact Registry repo $REPO in $REGION"
  gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION"
fi
# Each image is ~25 GB; keep only the two newest.
gcloud artifacts repositories set-cleanup-policies "$REPO" --location "$REGION" \
  --policy "$HERE/ar-cleanup-policy.json" --no-dry-run >/dev/null

echo "==> Storing the API key in Secret Manager ($SECRET)"
if ! gcloud secrets describe "$SECRET" >/dev/null 2>&1; then
  printf %s "$VLLM_API_KEY" | gcloud secrets create "$SECRET" --replication-policy automatic --data-file=-
elif [[ "$(gcloud secrets versions access latest --secret "$SECRET")" != "$VLLM_API_KEY" ]]; then
  printf %s "$VLLM_API_KEY" | gcloud secrets versions add "$SECRET" --data-file=-
fi
gcloud secrets add-iam-policy-binding "$SECRET" --member "serviceAccount:$RUNTIME_SA" \
  --role roles/secretmanager.secretAccessor >/dev/null

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  echo "==> Building $IMAGE on Cloud Build (~25 min; weights are baked in)"
  gcloud builds submit "$HERE" --config "$HERE/cloudbuild.yaml" \
    --region "$REGION" --substitutions "_IMAGE=$IMAGE"
else
  IMAGE="$(gcloud artifacts docker images list "${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}" \
    --sort-by=~UPDATE_TIME --limit 1 --format 'value(format("{}@{}", package, version))')"
  echo "==> Skipping build, redeploying $IMAGE"
fi

# Older deploys set the key as a plain env var; it has to go before the secret can use the name.
SECRET_FLAGS=(--set-secrets "VLLM_API_KEY=${SECRET}:latest")
if gcloud run services describe "$SERVICE" --region "$REGION" --format json 2>/dev/null | python3 -c '
import json, sys
env = json.load(sys.stdin)["spec"]["template"]["spec"]["containers"][0].get("env", [])
sys.exit(0 if any(e["name"] == "VLLM_API_KEY" and "value" in e for e in env) else 1)'; then
  SECRET_FLAGS=(--remove-env-vars VLLM_API_KEY "${SECRET_FLAGS[@]}")
fi

echo "==> Deploying $SERVICE (L4, min-instances=$MIN_INSTANCES)"
# vLLM needs minutes to start after scale-to-zero (image pull + weight load). The
# startup probe waits up to 10 min on /health, and requests may wait 15 min
# (--timeout 900) so a request that triggers a cold start is not cut off.
gcloud run deploy "$SERVICE" \
  --image "$IMAGE" \
  --region "$REGION" \
  --gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy \
  --cpu 8 --memory 32Gi --no-cpu-throttling \
  --min-instances "$MIN_INSTANCES" --max-instances 1 \
  --concurrency 16 --timeout 900 \
  --port 8080 \
  --startup-probe "httpGet.path=/health,httpGet.port=8080,initialDelaySeconds=0,periodSeconds=10,timeoutSeconds=5,failureThreshold=60" \
  "${SECRET_FLAGS[@]}" \
  --allow-unauthenticated

URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')"
echo "==> Deployed: $URL"
echo "==> Smoke test (a cold start can take a few minutes)"
VLLM_API_KEY="$VLLM_API_KEY" python3 "$HERE/smoke_test.py" --url "$URL" --timeout 900
