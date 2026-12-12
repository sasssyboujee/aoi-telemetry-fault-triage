#!/usr/bin/env python3
"""Run a quick 25-die (5x5) local dry-run across all 6 modes for dashboard preview & verification."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench.hal import DUTSample
from src.bench.simulator import SimulatedBenchController, render_oscilloscope_plot
from src.metrology.alignment import register_optical_pair
from src.metrology.image_quality import measure_image_quality
from src.metrology.signal_gates import evaluate_electrical_motion_gates, evaluate_optical_gates
from src.schemas.telemetry import CSV_COLUMN_ORDER, InspectionEventRecord
from src.triage.gemini_triage import GeminiFaultTriager, offline_deterministic_triage
from src.vision.onnx_inspector import OnnxVisionInspector


def _discover_samples() -> list[DUTSample]:
    samples: list[DUTSample] = []

    pcb_temps = sorted((ROOT_DIR / "data" / "raw" / "DeepPCB" / "PCBData").glob("*/*/*_temp.jpg"))[:15]
    for tp in pcb_temps:
        test_p = tp.with_name(tp.name.replace("_temp.jpg", "_test.jpg"))
        if test_p.exists():
            samples.append(
                DUTSample(
                    sample_id=tp.stem.replace("_temp", ""),
                    dataset_source="deeppcb",
                    template_path=tp,
                    defective_path=test_p,
                    defect_label="pcb_defect",
                    px_per_mm=48.0,
                )
            )

    for cat in ("transistor", "grid"):
        good_list = sorted((ROOT_DIR / "data" / "raw" / "mvtec_ad" / cat / "test" / "good").glob("*.png"))
        bad_list = sorted(
            p for p in (ROOT_DIR / "data" / "raw" / "mvtec_ad" / cat / "test").glob("*/*.png") if p.parent.name != "good"
        )
        if good_list and bad_list:
            for i in range(5):
                g_p = good_list[i % len(good_list)]
                b_p = bad_list[i % len(bad_list)]
                samples.append(
                    DUTSample(
                        sample_id=f"{cat}_{b_p.parent.name}_{b_p.stem}",
                        dataset_source=f"mvtec_{cat}",  # type: ignore[arg-type]
                        template_path=g_p,
                        defective_path=b_p,
                        defect_label=b_p.parent.name,
                        px_per_mm=64.0,
                    )
                )
    if not samples:
        raise RuntimeError("No datasets found. Run scripts/fetch_datasets.py first.")
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local 25-die AOI dry-run batch.")
    parser.add_argument("--dies", type=int, default=25)
    parser.add_argument("--run-id", type=str, default="demo_run")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    triager = GeminiFaultTriager(api_key=api_key) if api_key else None

    out_dir = ROOT_DIR / "outputs" / "runs" / args.run_id
    for sub in ("images", "overlays", "telemetry", "scope_plots"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    bench = SimulatedBenchController(seed=42)
    bench.home()
    inspector = OnnxVisionInspector()
    samples = _discover_samples()

    # Deterministic schedule covering all 6 modes across the 5x5 grid
    mode_cycle = [
        "NOMINAL_PASS",
        "NOMINAL_PASS",
        "NOMINAL_PASS",
        "TRUE_SURFACE_DEFECT",
        "NOMINAL_PASS",
        "MECHANICAL_BACKLASH_SLIP",
        "NOMINAL_PASS",
        "TRUE_SURFACE_DEFECT",
        "ILLUMINATION_DRIFT_DROP",
        "NOMINAL_PASS",
        "NOMINAL_PASS",
        "MECHANICAL_STALL_JAM",
        "OPTICAL_DEFOCUS_VIBRATION",
    ]

    cols = 5
    events_ndjson: list[str] = []
    triage_ndjson: list[str] = []

    for idx in range(args.dies):
        row_i = idx // cols
        col_i = idx % cols
        sample = samples[idx % len(samples)]
        fault_mode = mode_cycle[idx % len(mode_cycle)]

        bundle = bench.move_and_capture(
            run_id=args.run_id,
            wafer_id="W01",
            die_row=row_i,
            die_col=col_i,
            target_x_mm=10.0 + col_i * 15.0,
            target_y_mm=10.0 + row_i * 15.0,
            sample=sample,
            fault_mode=fault_mode,
        )

        em = evaluate_electrical_motion_gates(bundle.telemetry_rows)
        al = register_optical_pair(bundle.template_image, bundle.captured_image, px_per_mm=sample.px_per_mm)
        iq = measure_image_quality(bundle.captured_image)
        og = evaluate_optical_gates(al, iq, dataset_source=sample.dataset_source)
        vis = inspector.inspect(sample.dataset_source, al.aligned_captured, template_bgr=bundle.template_image)

        overall_pass = bool(em.electrical_motion_gate_pass and og.optical_gate_pass and not vis.defect_detected)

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
            overall_pass=overall_pass,
            sim_ground_truth_fault=fault_mode,
        )
        events_ndjson.append(json.dumps(event.to_bq_json()))

        # Save telemetry CSV & scope plots for failed runs (plus first nominal die)
        if not overall_pass or idx == 0:
            csv_path = out_dir / "telemetry" / f"{bundle.event_id}.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMN_ORDER))
                writer.writeheader()
                for tr_row in bundle.telemetry_rows:
                    writer.writerow(tr_row.to_csv_dict())
            render_oscilloscope_plot(bundle.telemetry_rows, out_dir / "scope_plots" / f"{bundle.event_id}_scope.png")

        if not overall_pass:
            overlay_img = vis.overlay_bgr if vis.overlay_bgr is not None else al.diff_overlay
            cv2.imwrite(str(out_dir / "images" / f"{bundle.event_id}_captured.png"), bundle.captured_image)
            cv2.imwrite(str(out_dir / "overlays" / f"{bundle.event_id}_overlay.png"), overlay_img)

            if triager is not None:
                triage_rec = triager.triage_if_failed(
                    event=event,
                    telemetry_rows=bundle.telemetry_rows,
                    captured_bgr=bundle.captured_image,
                    overlay_bgr=overlay_img,
                )
            else:
                triage_rec = offline_deterministic_triage(event)

            if triage_rec is not None:
                triage_ndjson.append(json.dumps(triage_rec.to_bq_json()))

    (out_dir / "inspection_events.ndjson").write_text("\n".join(events_ndjson) + "\n", encoding="utf-8")
    (out_dir / "fault_triage_reports.ndjson").write_text(
        ("\n".join(triage_ndjson) + "\n") if triage_ndjson else "", encoding="utf-8"
    )
    print(
        f"[Demo Batch Complete] dies={args.dies} | triaged_failures={len(triage_ndjson)} | "
        f"mode={'live_gemini' if triager else 'offline_fallback'} | dir={out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
