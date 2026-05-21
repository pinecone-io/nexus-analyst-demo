#!/usr/bin/env bash
# Deploy the classic baseline agent to Cloud Run.
#
# Required env: GCP_PROJECT (defaults below).
# Optional env: REGION, SERVICE, SERVICE_ACCOUNT, DEPLOY_ENV, MIN_INSTANCES,
#               MAX_INSTANCES, PINECONE_INDEX, PINECONE_NAMESPACE.

set -euo pipefail

PROJECT="${GCP_PROJECT:-your-gcp-project}"
# Vertex AI project (Claude + Gemini). Override with VERTEX_PROJECT_ID.
VERTEX_PROJECT="${VERTEX_PROJECT_ID:-your-vertex-project}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-nexus-analyst-classic}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-${SERVICE}@${PROJECT}.iam.gserviceaccount.com}"
DEPLOY_ENV="${DEPLOY_ENV:-production}"
MIN_INSTANCES="${MIN_INSTANCES:-1}"
MAX_INSTANCES="${MAX_INSTANCES:-10}"
LOG_BUCKET="${LOG_BUCKET:-}"   # GCS bucket for run logs; empty = logging no-ops

PINECONE_INDEX="${PINECONE_INDEX:-nexus-analyst-classic}"
PINECONE_NAMESPACE="${PINECONE_NAMESPACE:-combined_demo}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/agent-classic"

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
PINECONE_INDEX=${PINECONE_INDEX},\
PINECONE_NAMESPACE=${PINECONE_NAMESPACE},\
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
  --set-secrets="PINECONE_API_KEY=pinecone-api-key:latest,STREAM_SHARED_SECRET=nexus-analyst-bearer:latest"

URL=$(gcloud run services describe "$SERVICE" \
  --region="$REGION" --project="$PROJECT" \
  --format='value(status.url)')

echo
echo "Deployed: $URL"
echo "Smoke test: curl -s ${URL}/livez"
