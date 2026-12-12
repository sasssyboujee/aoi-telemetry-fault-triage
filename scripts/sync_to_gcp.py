#!/usr/bin/env python3
"""Sync a local inspection run directory to GCS + BigQuery via FREE batch load jobs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.cloud.gcp_client import GCPTelemetryClient

BQ_SCHEMAS_DIR = ROOT_DIR / "infra" / "bq_schemas"


def sync_run(run_dir: Path) -> None:
    load_dotenv()
    project_id = os.getenv("GCP_PROJECT_ID", "").strip()
    bucket_name = os.getenv("GCS_BUCKET_NAME", "").strip()
    dataset_id = os.getenv("BQ_DATASET", "kla_aoi_telemetry").strip()
    region = os.getenv("GCP_REGION", "us-central1").strip()

    if not project_id or not bucket_name:
        raise ValueError("GCP_PROJECT_ID and GCS_BUCKET_NAME must be set in .env before syncing.")

    events_file = run_dir / "inspection_events.ndjson"
    triage_file = run_dir / "fault_triage_reports.ndjson"
    if not events_file.exists():
        raise FileNotFoundError(f"Missing {events_file}")

    client = GCPTelemetryClient(
        project_id=project_id,
        bucket_name=bucket_name,
        dataset_id=dataset_id,
        location=region,
    )

    events = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    run_id = run_dir.name

    uploaded_blobs = 0
    for ev in events:
        if ev.get("overall_pass"):
            continue  # Cost guardrail: archive failure artifacts only
        eid = ev["event_id"]
        for field_name, local_rel in [
            ("gcs_image_uri", f"images/{eid}_captured.png"),
            ("gcs_overlay_uri", f"overlays/{eid}_overlay.png"),
            ("gcs_telemetry_csv_uri", f"telemetry/{eid}.csv"),
        ]:
            local_p = run_dir / local_rel
            if local_p.exists():
                ev[field_name] = client.upload_file(local_p, f"runs/{run_id}/{local_rel}")
                uploaded_blobs += 1

    loaded_events = client.batch_load_ndjson(
        table_name="inspection_events",
        records=events,
        schema_path=BQ_SCHEMAS_DIR / "inspection_events.json",
    )

    loaded_triage = 0
    if triage_file.exists():
        triage_rows = [
            json.loads(line)
            for line in triage_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        loaded_triage = client.batch_load_ndjson(
            table_name="fault_triage_reports",
            records=triage_rows,
            schema_path=BQ_SCHEMAS_DIR / "fault_triage_reports.json",
        )

    print(
        f"[GCP Sync Complete] run={run_id} | failure_blobs={uploaded_blobs} | "
        f"bq_events={loaded_events} | bq_triage={loaded_triage} ($0 streaming cost)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload run artifacts to GCS and BigQuery.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Path to outputs/runs/<run_id>")
    args = parser.parse_args()
    sync_run(args.run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
