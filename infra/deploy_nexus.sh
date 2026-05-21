#!/usr/bin/env bash
# Deploy the Nexus-powered hero agent to Cloud Run.
#
# Required env: GCP_PROJECT (defaults below).
# Optional env: REGION, SERVICE, SERVICE_ACCOUNT, DEPLOY_ENV, MIN_INSTANCES,
#               MAX_INSTANCES, NEXUS_CONTEXT_ID, NEXUS_API_URL.

set -euo pipefail

PROJECT="${GCP_PROJECT:-your-gcp-project}"
# Vertex AI project (Claude + Gemini). Override with VERTEX_PROJECT_ID.
VERTEX_PROJECT="${VERTEX_PROJECT_ID:-your-vertex-project}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-nexus-analyst-nexus}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-${SERVICE}@${PROJECT}.iam.gserviceaccount.com}"
DEPLOY_ENV="${DEPLOY_ENV:-production}"
MIN_INSTANCES="${MIN_INSTANCES:-1}"
MAX_INSTANCES="${MAX_INSTANCES:-10}"
LOG_BUCKET="${LOG_BUCKET:-}"   # GCS bucket for run logs; empty = logging no-ops

NEXUS_API_URL="${NEXUS_API_URL:-https://<your-nexus-host>/api/v0}"
NEXUS_CONTEXT_ID="${NEXUS_CONTEXT_ID:-}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/agent-nexus"

if [[ -z "$NEXUS_CONTEXT_ID" ]]; then
  echo "ERROR: NEXUS_CONTEXT_ID must be set" >&2
  exit 1
fi

echo "Deploying $SERVICE from $(pwd) to $REGION (project=$PROJECT, env=$DEPLOY_ENV)"

gcloud run deploy "$SERVICE" \
  --source=. \
  --region="$REGION" \
  --project="$PROJECT" \
  --service-account="$SERVICE_ACCOUNT" \
  --allow-unauthenticated \
  --memory=2Gi --cpu=1 \
  --concurrency=40 \
  --min-instances="$MIN_INSTANCES" \
  --max-instances="$MAX_INSTANCES" \
  --timeout=600 \
  --set-env-vars="\
NEXUS_API_URL=${NEXUS_API_URL},\
NEXUS_CONTEXT_ID=${NEXUS_CONTEXT_ID},\
GCP_PROJECT=${PROJECT},\
BQ_LOCATION=US,\
BQ_MAX_BYTES_BILLED=1073741824,\
BQ_TIMEOUT_SECONDS=5,\
VERTEX_PROJECT_ID=${VERTEX_PROJECT},\
VERTEX_LOCATION=global,\
MODEL=claude-sonnet-4-6,\
AGENT_MAX_STEPS=25,\
LOG_BUCKET=${LOG_BUCKET},\
DEPLOY_ENV=${DEPLOY_ENV}" \
  --set-secrets="NEXUS_API_KEY=nexus-api-key:latest,STREAM_SHARED_SECRET=nexus-analyst-bearer:latest"

URL=$(gcloud run services describe "$SERVICE" \
  --region="$REGION" --project="$PROJECT" \
  --format='value(status.url)')

echo
echo "Deployed: $URL"
echo "Smoke test: curl -s ${URL}/livez"
