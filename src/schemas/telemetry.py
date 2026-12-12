from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

TelemetryPhase = Literal["ACCEL", "CRUISE", "DECEL", "SETTLE", "CAPTURE"]
DatasetSource = Literal["deeppcb", "mvtec_transistor", "mvtec_grid"]

CSV_COLUMN_ORDER: tuple[str, ...] = (
    "timestamp_ms",
    "run_id",
    "die_id",
    "phase",
    "cmd_x_mm",
    "cmd_y_mm",
    "enc_x_mm",
    "enc_y_mm",
    "pos_err_x_um",
    "pos_err_y_um",
    "bus_voltage_v",
    "motor_current_ma",
    "led_pwm_cmd_pct",
    "led_current_ma",
    "trigger_active",
)


class TelemetrySampleRow(BaseModel):
    """Single 50 Hz (20 ms) synchronized electromechanical & illumination sample."""

    timestamp_ms: float = Field(ge=0.0)
    run_id: str = Field(min_length=1)
    die_id: str = Field(min_length=1)
    phase: TelemetryPhase
    cmd_x_mm: float
    cmd_y_mm: float
    enc_x_mm: float
    enc_y_mm: float
    pos_err_x_um: float
    pos_err_y_um: float
    bus_voltage_v: float = Field(ge=0.0, le=24.0)
    motor_current_ma: float = Field(ge=0.0, le=5000.0)
    led_pwm_cmd_pct: float = Field(ge=0.0, le=100.0)
    led_current_ma: float = Field(ge=0.0, le=2000.0)
    trigger_active: int = Field(ge=0, le=1)

    def to_csv_dict(self) -> dict[str, object]:
        data = self.model_dump()
        return {col: data[col] for col in CSV_COLUMN_ORDER}


class InspectionEventRecord(BaseModel):
    """Summary record persisted to BigQuery `inspection_events` (via NDJSON batch load)."""

    event_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    wafer_id: str = Field(min_length=1)
    die_row: int = Field(ge=0)
    die_col: int = Field(ge=0)
    dataset_source: DatasetSource
    sample_id: str = Field(min_length=1)
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Deterministic Electromechanical Summary
    cmd_x_mm: float
    cmd_y_mm: float
    enc_x_mm: float
    enc_y_mm: float
    pos_err_norm_um: float = Field(ge=0.0)
    settling_rms_um: float = Field(ge=0.0)
    peak_motor_current_ma: float = Field(ge=0.0)
    mean_hold_current_ma: float = Field(ge=0.0)
    min_bus_voltage_v: float = Field(ge=0.0)
    led_pwm_cmd_pct: float = Field(ge=0.0, le=100.0)
    mean_led_current_ma: float = Field(ge=0.0)
    electrical_motion_gate_pass: bool

    # Deterministic Optical Metrology Summary
    reg_dx_um: float
    reg_dy_um: float
    ncc_alignment_score: float = Field(ge=-1.0, le=1.0)
    mean_luma: float = Field(ge=0.0, le=255.0)
    laplacian_sharpness: float = Field(ge=0.0)
    optical_gate_pass: bool

    # Edge ONNX Vision Inference Summary
    model_name: str = Field(min_length=1)
    defect_detected: bool
    top_defect_class: str = Field(default="none")
    max_score: float = Field(ge=0.0)
    defect_count: int = Field(ge=0)
    inference_latency_ms: float = Field(ge=0.0)

    # Verdict & Storage Links
    overall_pass: bool
    gcs_image_uri: Optional[str] = None
    gcs_overlay_uri: Optional[str] = None
    gcs_telemetry_csv_uri: Optional[str] = None
    sim_ground_truth_fault: Optional[str] = Field(
        default=None,
        description="Simulator ground-truth mode for Phase 3 benchmarking only; never sent to Gemini.",
    )

    def to_bq_json(self) -> dict[str, object]:
        payload = self.model_dump(mode="json")
        return payload

    def to_bq_json_dict(self) -> dict[str, object]:
        return self.to_bq_json()
