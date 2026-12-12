from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Iterable

from google.cloud import bigquery, storage


class GCPTelemetryClient:
    """Scale-to-zero GCP client using GCS + FREE BigQuery NDJSON batch load jobs."""

    def __init__(
        self,
        *,
        project_id: str,
        bucket_name: str,
        dataset_id: str = "kla_aoi_telemetry",
        location: str = "us-central1",
    ) -> None:
        self.project_id = project_id
        self.bucket_name = bucket_name
        self.dataset_id = dataset_id
        self.location = location
        self.storage_client = storage.Client(project=project_id)
        self.bq_client = bigquery.Client(project=project_id, location=location)

    def upload_file(self, local_path: Path, gcs_blob_path: str) -> str:
        bucket = self.storage_client.bucket(self.bucket_name)
        blob = bucket.blob(gcs_blob_path)
        blob.upload_from_filename(str(local_path))
        return f"gs://{self.bucket_name}/{gcs_blob_path}"

    def batch_load_ndjson(
        self,
        *,
        table_name: str,
        records: Iterable[dict],
        schema_path: Path,
    ) -> int:
        rows = list(records)
        if not rows:
            return 0

        schema_json = json.loads(schema_path.read_text(encoding="utf-8"))
        bq_schema = [
            bigquery.SchemaField(
                name=col["name"],
                field_type=col["type"],
                mode=col.get("mode", "NULLABLE"),
            )
            for col in schema_json
        ]

        ndjson_bytes = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
        table_ref = f"{self.project_id}.{self.dataset_id}.{table_name}"
        job_config = bigquery.LoadJobConfig(
            schema=bq_schema,
            source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
        load_job = self.bq_client.load_table_from_file(
            io.BytesIO(ndjson_bytes),
            table_ref,
            job_config=job_config,
        )
        load_job.result()
        return len(rows)
