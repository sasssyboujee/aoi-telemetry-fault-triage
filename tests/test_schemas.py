import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.schemas.telemetry import (
    CSV_COLUMN_ORDER,
    InspectionEventRecord,
    TelemetrySampleRow,
)
from src.schemas.triage import FaultTriageReport, PersistedTriageRecord


def test_telemetry_csv_row_ordering_and_validation() -> None:
    row = TelemetrySampleRow(
        timestamp_ms=20.0,
        run_id="RUN_01",
        die_id="W01_R00_C01",
        phase="CRUISE",
        cmd_x_mm=11.25,
        cmd_y_mm=20.0,
        enc_x_mm=11.248,
        enc_y_mm=20.001,
        pos_err_x_um=-2.0,
        pos_err_y_um=1.0,
        bus_voltage_v=11.92,
        motor_current_ma=460.0,
        led_pwm_cmd_pct=80.0,
        led_current_ma=239.0,
        trigger_active=0,
    )
    csv_dict = row.to_csv_dict()
    assert tuple(csv_dict.keys()) == CSV_COLUMN_ORDER

    with pytest.raises(ValidationError):
        TelemetrySampleRow(
            timestamp_ms=-1.0,
            run_id="RUN_01",
            die_id="W01_R00_C01",
            phase="CRUISE",
            cmd_x_mm=10.0,
            cmd_y_mm=20.0,
            enc_x_mm=10.0,
            enc_y_mm=20.0,
            pos_err_x_um=0.0,
            pos_err_y_um=0.0,
            bus_voltage_v=12.0,
            motor_current_ma=200.0,
            led_pwm_cmd_pct=80.0,
            led_current_ma=240.0,
            trigger_active=0,
        )


def test_inspection_event_bq_serialization_matches_schema() -> None:
    schema_path = Path("infra/bq_schemas/inspection_events.json")
    bq_fields = {col["name"] for col in json.loads(schema_path.read_text())}

    event = InspectionEventRecord(
        event_id="EVT_001",
        run_id="RUN_01",
        wafer_id="W01",
        die_row=0,
        die_col=1,
        dataset_source="deeppcb",
        sample_id="00041000",
        cmd_x_mm=15.0,
        cmd_y_mm=20.0,
        enc_x_mm=14.998,
        enc_y_mm=20.001,
        pos_err_norm_um=2.24,
        settling_rms_um=3.1,
        peak_motor_current_ma=610.0,
        mean_hold_current_ma=180.0,
        min_bus_voltage_v=11.78,
        led_pwm_cmd_pct=80.0,
        mean_led_current_ma=240.0,
        electrical_motion_gate_pass=True,
        reg_dx_um=1.5,
        reg_dy_um=-0.8,
        ncc_alignment_score=0.96,
        mean_luma=165.0,
        laplacian_sharpness=450.0,
        optical_gate_pass=True,
        model_name="deeppcb_yolov8n_smoke",
        defect_detected=False,
        top_defect_class="none",
        max_score=0.05,
        defect_count=0,
        inference_latency_ms=12.4,
        overall_pass=True,
    )
    serialized = event.to_bq_json()
    assert set(serialized.keys()) == bq_fields


def test_triage_report_bounds_and_bq_schema() -> None:
    with pytest.raises(ValidationError):
        FaultTriageReport(
            event_id="EVT_002",
            root_cause_category="MECHANICAL_BACKLASH_SLIP",
            severity="HIGH",
            confidence_score=1.4,  # Out of [0, 1] range
            is_tool_induced_false_defect=True,
            target_subsystem="MOTION_STAGE",
            telemetry_evidence=["pos_err_x_um = -180.0 at t=180ms"],
            visual_evidence=["Uniform X-axis registration shift"],
            recommended_corrective_actions=["Inspect shaft coupler set-screws"],
            hardware_maintenance_required=True,
        )

    schema_path = Path("infra/bq_schemas/fault_triage_reports.json")
    bq_fields = {col["name"] for col in json.loads(schema_path.read_text())}

    persisted = PersistedTriageRecord(
        event_id="EVT_002",
        gemini_model="gemini-3.5-flash",
        prompt_tokens=920,
        completion_tokens=210,
        root_cause_category="MECHANICAL_BACKLASH_SLIP",
        severity="HIGH",
        confidence_score=0.93,
        is_tool_induced_false_defect=True,
        target_subsystem="MOTION_STAGE",
        telemetry_evidence=[
            "pos_err_x_um reached -185.0 um during CAPTURE at t=880ms",
            "peak_motor_current_ma remained nominal at 612.0 mA",
        ],
        visual_evidence=["Global horizontal shift visible in template diff overlay"],
        recommended_corrective_actions=[
            "Check NEMA-17 flexible shaft coupler for slippage",
            "Re-home X axis and run 20-cycle backlash verification",
        ],
        hardware_maintenance_required=True,
    )
    assert set(persisted.to_bq_json().keys()) == bq_fields
