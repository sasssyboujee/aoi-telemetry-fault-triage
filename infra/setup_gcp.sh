#!/usr/bin/env bash
# Idempotent GCP provisioning & scale-to-zero Cloud Run deployment (us-central1).
# Keeps monthly spend near $0.00-$2.00 within Google Developer Program / AI Pro credits.

set -euo pipefail

export PATH="/opt/homebrew/share/google-cloud-sdk/bin:/opt/homebrew/bin:${PATH}"
export CLOUDSDK_CORE_DISABLE_PROMPTS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  source "${REPO_ROOT}/.env"
  set +a
fi

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID in .env}"
REGION="${GCP_REGION:-us-central1}"
BUCKET_NAME="${GCS_BUCKET_NAME:-${PROJECT_ID}-kla-aoi-artifacts}"
BQ_DATASET="${BQ_DATASET:-kla_aoi_telemetry}"
AR_REPO="kla-aoi-repo"
SERVICE_NAME="kla-aoi-dashboard"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/${SERVICE_NAME}:latest"

if [[ "${1:-}" == "--verify" ]]; then
  echo "[Verify] Checking Cloud Run service & BigQuery tables in ${PROJECT_ID} (${REGION})..."
  gcloud run services describe "${SERVICE_NAME}" \
    --project="${PROJECT_ID}" \
    --region="${REGION}" \
    --format="yaml(status.url,spec.template.metadata.annotations)"
  bq ls --project_id="${PROJECT_ID}" "${BQ_DATASET}"
  exit 0
fi

echo "[1/6] Setting project & enabling required APIs..."
gcloud config set project "${PROJECT_ID}"
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  bigquery.googleapis.com \
  storage.googleapis.com

echo "[2/6] Provisioning GCS bucket (${BUCKET_NAME}) in ${REGION} with 30-day lifecycle..."
if ! gcloud storage buckets describe "gs://${BUCKET_NAME}" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${BUCKET_NAME}" \
    --location="${REGION}" \
    --uniform-bucket-level-access
fi

LIFECYCLE_JSON="$(mktemp)"
cat > "${LIFECYCLE_JSON}" <<'EOF'
{
  "rule": [
    {
      "action": {"type": "Delete"},
      "condition": {"age": 30, "matchesPrefix": ["runs/"]}
    }
  ]
}
EOF
gcloud storage buckets update "gs://${BUCKET_NAME}" --lifecycle-file="${LIFECYCLE_JSON}"
rm -f "${LIFECYCLE_JSON}"

echo "[3/6] Creating partitioned & clustered BigQuery dataset + tables..."
if ! bq show "${PROJECT_ID}:${BQ_DATASET}" >/dev/null 2>&1; then
  bq --location="${REGION}" mk --dataset "${PROJECT_ID}:${BQ_DATASET}"
fi

if ! bq show "${PROJECT_ID}:${BQ_DATASET}.inspection_events" >/dev/null 2>&1; then
  bq mk --table \
    --time_partitioning_field=ingested_at \
    --time_partitioning_type=DAY \
    --clustering_fields=dataset_source,overall_pass \
    "${PROJECT_ID}:${BQ_DATASET}.inspection_events" \
    "${REPO_ROOT}/infra/bq_schemas/inspection_events.json"
fi

if ! bq show "${PROJECT_ID}:${BQ_DATASET}.fault_triage_reports" >/dev/null 2>&1; then
  bq mk --table \
    --time_partitioning_field=triage_timestamp \
    --time_partitioning_type=DAY \
    --clustering_fields=root_cause_category,severity \
    "${PROJECT_ID}:${BQ_DATASET}.fault_triage_reports" \
    "${REPO_ROOT}/infra/bq_schemas/fault_triage_reports.json"
fi

echo "[4/6] Configuring Artifact Registry repo + 2-version cleanup policy..."
if ! gcloud artifacts repositories describe "${AR_REPO}" --location="${REGION}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${AR_REPO}" \
    --repository-format=docker \
    --location="${REGION}"
fi

POLICY_JSON="$(mktemp)"
cat > "${POLICY_JSON}" <<'EOF'
[
  {
    "name": "keep-latest-two",
    "action": {"type": "Keep"},
    "mostRecentVersions": {"keepCount": 2}
  }
]
EOF
gcloud artifacts repositories set-cleanup-policies "${AR_REPO}" \
  --location="${REGION}" \
  --policy="${POLICY_JSON}"
rm -f "${POLICY_JSON}"

echo "[5/6] Building container image via Cloud Build..."
gcloud builds submit "${REPO_ROOT}" --tag "${IMAGE_URI}"

echo "[6/6] Deploying scale-to-zero Cloud Run service (${SERVICE_NAME})..."
gcloud run deploy "${SERVICE_NAME}" \
  --image="${IMAGE_URI}" \
  --region="${REGION}" \
  --platform=managed \
  --allow-unauthenticated \
  --min-instances=0 \
  --max-instances=1 \
  --cpu=1 \
  --memory=512Mi \
  --cpu-throttling \
  --port=8080 \
  --set-env-vars="GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},GCS_BUCKET_NAME=${BUCKET_NAME},BQ_DATASET=${BQ_DATASET}"

echo "[Done] Deployed scale-to-zero dashboard. Run '$0 --verify' to inspect status."
