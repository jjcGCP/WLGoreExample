#!/usr/bin/env bash
# Deploy the W. L. Gore Patent Funnel FastAPI service to Google Cloud Run.
# Usage: bash scripts/deploy_cloud_run.sh YOUR_GCP_PROJECT_ID [CLOUD_RUN_REGION] [BQ_DATASET]
set -euo pipefail

# === CHANGE ME: Pass your GCP project ID as arg 1 or replace YOUR_GCP_PROJECT_ID below ===
PROJECT_ID="${1:-YOUR_GCP_PROJECT_ID}"
REGION="${2:-us-central1}"
SERVICE_NAME="gore-patent-funnel"
# === CHANGE ME: Replace WL_Gore with your target BigQuery dataset name if different ===
BQ_DATASET="${3:-WL_Gore}"
BQ_LOCATION="US"
SA_NAME="gore-patent-demo-sa"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
SECRET_NAME="gore-demo-api-token"

if [[ "${PROJECT_ID}" == "YOUR_GCP_PROJECT_ID" ]]; then
  echo "ERROR: Pass your GCP project ID as argument 1, e.g.:" >&2
  echo "  bash scripts/deploy_cloud_run.sh my-gcp-project us-central1" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

run_gcloud() {
  gcloud "$@"
}

echo "=== 1. Enabling required APIs in ${PROJECT_ID} ==="
run_gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  bigquery.googleapis.com \
  aiplatform.googleapis.com \
  discoveryengine.googleapis.com \
  --project="${PROJECT_ID}"

echo "=== 2. Ensuring least-privilege Service Account (${SA_EMAIL}) ==="
if ! run_gcloud iam service-accounts describe "${SA_EMAIL}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  run_gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="WL Gore Patent Funnel Cloud Run SA" \
    --project="${PROJECT_ID}"
fi

for ROLE in \
  "roles/bigquery.jobUser" \
  "roles/bigquery.dataEditor" \
  "roles/aiplatform.user" \
  "roles/discoveryengine.viewer"; do
  run_gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="${ROLE}" \
    --condition=None \
    --quiet >/dev/null
done

echo "=== 3. Ensuring Secret Manager bearer token (${SECRET_NAME}) ==="
if ! run_gcloud secrets describe "${SECRET_NAME}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  run_gcloud secrets create "${SECRET_NAME}" \
    --replication-policy="automatic" \
    --project="${PROJECT_ID}"
  python3 -c "import secrets, sys; sys.stdout.write(secrets.token_hex(32))" \
    | run_gcloud secrets versions add "${SECRET_NAME}" \
        --data-file=- \
        --project="${PROJECT_ID}"
fi

run_gcloud secrets add-iam-policy-binding "${SECRET_NAME}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/secretmanager.secretAccessor" \
  --project="${PROJECT_ID}" \
  --quiet >/dev/null

echo "=== 4. Building & deploying ${SERVICE_NAME} to Cloud Run (${REGION}) ==="
# --no-allow-unauthenticated enforces Cloud Run IAM; --no-cpu-throttling keeps async background runs active
run_gcloud run deploy "${SERVICE_NAME}" \
  --source="${APP_DIR}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --service-account="${SA_EMAIL}" \
  --no-allow-unauthenticated \
  --timeout=900 \
  --memory=2Gi \
  --cpu=2 \
  --concurrency=10 \
  --min-instances=0 \
  --max-instances=5 \
  --cpu-boost \
  --no-cpu-throttling \
  --set-env-vars="GORE_DEMO_PROJECT_ID=${PROJECT_ID},GORE_DEMO_DATASET_ID=${BQ_DATASET},GORE_DEMO_BQ_LOCATION=${BQ_LOCATION},GORE_DEMO_EXPORT_DIR=/tmp/gore_exports" \
  --set-secrets="GORE_DEMO_API_TOKEN=${SECRET_NAME}:latest"

SERVICE_URL="$(run_gcloud run services describe "${SERVICE_NAME}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --format='value(status.url)')"

echo ""
echo "Deployed securely (IAM-protected): ${SERVICE_URL}"
echo "Health check:"
echo "  curl -H \"Authorization: Bearer \$(gcloud auth print-identity-token)\" \"${SERVICE_URL}/health\""
echo "Authenticated API call (Cloud Run IAM identity token + X-API-Key from Secret Manager '${SECRET_NAME}'):"
echo "  API_KEY=\$(gcloud secrets versions access latest --secret=${SECRET_NAME} --project=${PROJECT_ID})"
echo "  curl -H \"Authorization: Bearer \$(gcloud auth print-identity-token)\" -H \"X-API-Key: \${API_KEY}\" \"${SERVICE_URL}/api/v1/runs/<RUN_ID>/summary\""
