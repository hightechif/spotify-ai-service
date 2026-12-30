#!/usr/bin/env bash
# Deploy Spotify AI Assistant Gateway independently to Google Cloud Run
set -e

SERVICE_NAME="spotify-ai-service"
MCP_SERVICE_NAME="spotify-mcp-server"
REGION="${GCP_REGION:-asia-southeast1}"

echo "=================================================="
echo "Deploying ${SERVICE_NAME} to Google Cloud Run"
echo "Region: ${REGION}"
echo "=================================================="

# Check for HF_TOKEN in environment or local .env
if [ -z "$HF_TOKEN" ] && [ -f ".env" ]; then
  HF_TOKEN=$(grep -E "^HF_TOKEN=" .env | cut -d '=' -f2- | tr -d '"' | tr -d "'" || true)
fi

if [ -z "$HF_TOKEN" ]; then
  echo "Error: HF_TOKEN is not set in environment or spotify-ai-service/.env"
  exit 1
fi

# Resolve SPOTIFY_MCP_URL from env or Cloud Run service
if [ -z "$SPOTIFY_MCP_URL" ]; then
  if [ -f ".env" ]; then
    SPOTIFY_MCP_URL=$(grep -E "^SPOTIFY_MCP_URL=" .env | cut -d '=' -f2- | tr -d '"' | tr -d "'" || true)
  fi
fi

if [ -z "$SPOTIFY_MCP_URL" ] || [ "$SPOTIFY_MCP_URL" = "http://127.0.0.1:8001/sse" ]; then
  echo "Resolving MCP Server Cloud Run URL..."
  RESOLVED_URL=$(gcloud run services describe "${MCP_SERVICE_NAME}" --region "${REGION}" --format 'value(status.url)' 2>/dev/null || true)
  if [ -n "$RESOLVED_URL" ]; then
    SPOTIFY_MCP_URL="${RESOLVED_URL}/sse"
    echo "Found Cloud Run MCP server: ${SPOTIFY_MCP_URL}"
  else
    echo "Warning: ${MCP_SERVICE_NAME} not found in ${REGION}. Defaulting SPOTIFY_MCP_URL to local."
    SPOTIFY_MCP_URL="http://127.0.0.1:8001/sse"
  fi
fi

HF_BASE_URL="${HF_BASE_URL:-https://router.huggingface.co/v1}"
HF_MODEL="${HF_MODEL:-Qwen/Qwen3.8-27B:ovhcloud}"

echo "Using SPOTIFY_MCP_URL: ${SPOTIFY_MCP_URL}"

gcloud run deploy "${SERVICE_NAME}" \
  --source . \
  --region "${REGION}" \
  --allow-unauthenticated \
  --session-affinity \
  --timeout=3600 \
  --memory=1Gi \
  --cpu=1 \
  --min-instances=0 \
  --max-instances=2 \
  --set-env-vars="HF_TOKEN=${HF_TOKEN},HF_BASE_URL=${HF_BASE_URL},HF_MODEL=${HF_MODEL},SPOTIFY_MCP_URL=${SPOTIFY_MCP_URL}"

SERVICE_URL=$(gcloud run services describe "${SERVICE_NAME}" --region "${REGION}" --format 'value(status.url)' 2>/dev/null || true)
WS_URL=$(echo "${SERVICE_URL}" | sed 's|^https://|wss://|')

echo "=================================================="
echo "Deployment Complete!"
echo "Service Base URL:   ${SERVICE_URL}"
echo "WebSocket Endpoint: ${WS_URL}/chat"
echo "Health Check:       ${SERVICE_URL}/health"
echo "=================================================="
