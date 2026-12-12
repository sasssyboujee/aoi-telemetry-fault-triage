import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from dotenv import load_dotenv

from src.bench.hal import DUTSample
from src.bench.simulator import SimulatedBenchController
from src.metrology.alignment import register_optical_pair
from src.metrology.image_quality import measure_image_quality
from src.metrology.signal_gates import evaluate_electrical_motion_gates, evaluate_optical_gates
from src.schemas.telemetry import InspectionEventRecord
from src.schemas.triage import FaultTriageReport
from src.triage.gemini_triage import GeminiFaultTriager
from src.vision.onnx_inspector import OnnxVisionInspector


def _make_event(overall_pass: bool, event_id: str = "EVT_TEST_01") -> InspectionEventRecord:
    return InspectionEventRecord(
        event_id=event_id,
        run_id="RUN_TEST",
        wafer_id="W01",
        die_row=0,
        die_col=0,
        dataset_source="deeppcb",
        sample_id="00041000",
        cmd_x_mm=10.0,
        cmd_y_mm=10.0,
        enc_x_mm=9.82 if not overall_pass else 10.0,
        enc_y_mm=10.0,
        pos_err_norm_um=180.0 if not overall_pass else 3.2,
        settling_rms_um=4.2,
        peak_motor_current_ma=610.0,
        mean_hold_current_ma=180.0,
        min_bus_voltage_v=11.78,
        led_pwm_cmd_pct=80.0,
        mean_led_current_ma=240.0,
        electrical_motion_gate_pass=overall_pass,
        reg_dx_um=-180.0 if not overall_pass else 1.2,
        reg_dy_um=0.0,
        ncc_alignment_score=0.92,
        mean_luma=160.0,
        laplacian_sharpness=1400.0,
        optical_gate_pass=overall_pass,
        model_name="deeppcb_yolov8n_smoke",
        defect_detected=False,
        top_defect_class="none",
        max_score=0.04,
        defect_count=0,
        inference_latency_ms=4.5,
        overall_pass=overall_pass,
    )


class _FakeModels:
    def __init__(self, fail_first_429: bool = False, category: str = "MECHANICAL_BACKLASH_SLIP") -> None:
        self.count_calls = 0
        self.gen_calls = 0
        self.fail_first_429 = fail_first_429
        self.category = category

    def count_tokens(self, *, model: str, contents: list) -> SimpleNamespace:
        self.count_calls += 1
        return SimpleNamespace(total_tokens=980)

    def generate_content(self, *, model: str, contents: list, config: object) -> SimpleNamespace:
        self.gen_calls += 1
        if self.fail_first_429 and self.gen_calls == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: TPM quota temporarily exceeded")

        tool_induced = self.category != "TRUE_SURFACE_DEFECT"
        sub = {
            "TRUE_SURFACE_DEFECT": "DUT_SURFACE",
            "MECHANICAL_BACKLASH_SLIP": "MOTION_STAGE",
            "ILLUMINATION_DRIFT_DROP": "ILLUMINATION_MODULE",
        }[self.category]
        report = FaultTriageReport(
            event_id="EVT_TEST_01",
            root_cause_category=self.category,  # type: ignore[arg-type]
            severity="HIGH" if tool_induced else "MEDIUM",
            confidence_score=0.94,
            is_tool_induced_false_defect=tool_induced,
            target_subsystem=sub,  # type: ignore[arg-type]
            telemetry_evidence=["pos_err_norm_um=180.0 um at CAPTURE", "peak_motor_current_ma=610.0 mA"],
            visual_evidence=["Global horizontal translation visible in overlay"],
            recommended_corrective_actions=["Inspect NEMA-17 shaft coupler set-screw"],
            hardware_maintenance_required=tool_induced,
        )
        return SimpleNamespace(
            parsed=report,
            text=report.model_dump_json(),
            usage_metadata=SimpleNamespace(prompt_token_count=980, candidates_token_count=165),
        )


def test_passing_die_skips_gemini_with_zero_api_calls() -> None:
    fake_models = _FakeModels()
    triager = GeminiFaultTriager(client=SimpleNamespace(models=fake_models), sleep_fn=lambda _: None)
    img = np.full((128, 128, 3), 150, dtype=np.uint8)
    res = triager.triage_if_failed(
        event=_make_event(overall_pass=True),
        telemetry_rows=[],
        captured_bgr=img,
        overlay_bgr=img,
    )
    assert res is None
    assert fake_models.count_calls == 0
    assert fake_models.gen_calls == 0


@pytest.mark.parametrize(
    "category",
    ["TRUE_SURFACE_DEFECT", "MECHANICAL_BACKLASH_SLIP", "ILLUMINATION_DRIFT_DROP"],
)
def test_triage_count_tokens_backoff_and_schema_validation(category: str) -> None:
    fake_models = _FakeModels(fail_first_429=True, category=category)
    sleeps: list[float] = []
    triager = GeminiFaultTriager(
        client=SimpleNamespace(models=fake_models),
        sleep_fn=sleeps.append,
    )
    img = np.full((256, 256, 3), 140, dtype=np.uint8)
    res = triager.triage_if_failed(
        event=_make_event(overall_pass=False),
        telemetry_rows=[],
        captured_bgr=img,
        overlay_bgr=img,
    )
    assert res is not None
    assert res.root_cause_category == category
    assert fake_models.count_calls == 1
    assert fake_models.gen_calls == 2
    assert sleeps == [1.0]
    assert res.prompt_tokens == 980
    assert res.completion_tokens == 165


load_dotenv()


@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set in .env yet")
def test_live_gemini_multimodal_triage_smoke() -> None:
    bench = SimulatedBenchController(seed=99)
    inspector = OnnxVisionInspector(models_dir=Path("models"))
    triager = GeminiFaultTriager()

    pcb_temp = sorted(Path("data/raw/DeepPCB/PCBData").glob("*/*/*_temp.jpg"))[0]
    pcb_test = pcb_temp.with_name(pcb_temp.name.replace("_temp.jpg", "_test.jpg"))
    sample = DUTSample(
        sample_id=pcb_temp.stem.replace("_temp", ""),
        dataset_source="deeppcb",
        template_path=pcb_temp,
        defective_path=pcb_test,
        defect_label="pcb_defect",
        px_per_mm=48.0,
    )

    modes = [
        ("TRUE_SURFACE_DEFECT", False),
        ("MECHANICAL_BACKLASH_SLIP", True),
        ("ILLUMINATION_DRIFT_DROP", True),
    ]
    for idx, (mode, expected_tool_induced) in enumerate(modes):
        bundle = bench.move_and_capture(
            run_id="LIVE_SMOKE",
            wafer_id="W01",
            die_row=0,
            die_col=idx,
            target_x_mm=10.0 * (idx + 1),
            target_y_mm=10.0,
            sample=sample,
            fault_mode=mode,
        )
        em = evaluate_electrical_motion_gates(bundle.telemetry_rows)
        al = register_optical_pair(bundle.template_image, bundle.captured_image, px_per_mm=sample.px_per_mm)
        iq = measure_image_quality(bundle.captured_image)
        og = evaluate_optical_gates(al, iq, dataset_source=sample.dataset_source)
        vis = inspector.inspect(sample.dataset_source, al.aligned_captured, template_bgr=bundle.template_image)

        event = InspectionEventRecord(
            event_id=bundle.event_id,
            run_id=bundle.run_id,
            wafer_id=bundle.wafer_id,
            die_row=bundle.die_row,
            die_col=bundle.die_col,
            dataset_source=bundle.dataset_source,
            sample_id=bundle.sample_id,
            cmd_x_mm=em.cmd_x_mm,
            cmd_y_mm=em.cmd_y_mm,
            enc_x_mm=em.enc_x_mm,
            enc_y_mm=em.enc_y_mm,
            pos_err_norm_um=em.pos_err_norm_um,
            settling_rms_um=em.settling_rms_um,
            peak_motor_current_ma=em.peak_motor_current_ma,
            mean_hold_current_ma=em.mean_hold_current_ma,
            min_bus_voltage_v=em.min_bus_voltage_v,
            led_pwm_cmd_pct=em.led_pwm_cmd_pct,
            mean_led_current_ma=em.mean_led_current_ma,
            electrical_motion_gate_pass=em.electrical_motion_gate_pass,
            reg_dx_um=al.reg_dx_um,
            reg_dy_um=al.reg_dy_um,
            ncc_alignment_score=al.ncc_alignment_score,
            mean_luma=iq.mean_luma,
            laplacian_sharpness=iq.laplacian_sharpness,
            optical_gate_pass=og.optical_gate_pass,
            model_name=vis.model_name,
            defect_detected=vis.defect_detected,
            top_defect_class=vis.top_defect_class,
            max_score=vis.max_score,
            defect_count=vis.defect_count,
            inference_latency_ms=vis.inference_latency_ms,
            overall_pass=False,
        )
        triage = triager.triage_if_failed(
            event=event,
            telemetry_rows=bundle.telemetry_rows,
            captured_bgr=bundle.captured_image,
            overlay_bgr=vis.overlay_bgr if vis.overlay_bgr is not None else al.diff_overlay,
        )
        assert triage is not None
        assert triage.is_tool_induced_false_defect is expected_tool_induced
        assert len(triage.telemetry_evidence) >= 1
