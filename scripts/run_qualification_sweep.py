#!/usr/bin/env python3
"""Phase 3 Qualification Campaign: 196-die (14x14) wafer sweep with production ONNX + live Gemini triage.

Produces:
  - outputs/runs/qual_196_wafer/{inspection_events.ndjson, fault_triage_reports.ndjson, images/, overlays/, telemetry/, scope_plots/}
  - outputs/validation_plots/wafer_yield_map.png
  - outputs/validation_plots/repeatability_3sigma_cpk.png
  - outputs/validation_plots/triage_confusion_matrix.png
  - outputs/validation_plots/oscilloscope_fault_comparison.png
  - outputs/validation_plots/qualification_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from dotenv import load_dotenv

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench.hal import DUTSample  # noqa: E402
from src.bench.simulator import SimulatedBenchController, render_oscilloscope_plot  # noqa: E402
from src.metrology.alignment import register_optical_pair  # noqa: E402
from src.metrology.image_quality import measure_image_quality  # noqa: E402
from src.metrology.signal_gates import evaluate_electrical_motion_gates, evaluate_optical_gates  # noqa: E402
from src.schemas.telemetry import CSV_COLUMN_ORDER, InspectionEventRecord, TelemetrySampleRow  # noqa: E402
from src.triage.gemini_triage import GeminiFaultTriager, offline_deterministic_triage  # noqa: E402
from src.vision.onnx_inspector import OnnxVisionInspector  # noqa: E402

FAULT_CLASSES = [
    "TRUE_SURFACE_DEFECT",
    "MECHANICAL_BACKLASH_SLIP",
    "MECHANICAL_STALL_JAM",
    "ILLUMINATION_DRIFT_DROP",
    "OPTICAL_DEFOCUS_VIBRATION",
]

SHORT_LABELS = {
    "TRUE_SURFACE_DEFECT": "True\nDefect",
    "MECHANICAL_BACKLASH_SLIP": "Backlash\nSlip",
    "MECHANICAL_STALL_JAM": "Stall\nJam",
    "ILLUMINATION_DRIFT_DROP": "LED\nDroop",
    "OPTICAL_DEFOCUS_VIBRATION": "Defocus\nVib",
    "COMPOUND_OR_UNKNOWN": "Other",
}


def _discover_samples() -> dict[str, list[DUTSample]]:
    by_source: dict[str, list[DUTSample]] = {"deeppcb": [], "mvtec_transistor": [], "mvtec_grid": []}

    pcb_temps = sorted((ROOT_DIR / "data" / "raw" / "DeepPCB" / "PCBData").glob("*/*/*_temp.jpg"))[:60]
    for tp in pcb_temps:
        test_p = tp.with_name(tp.name.replace("_temp.jpg", "_test.jpg"))
        if test_p.exists():
            by_source["deeppcb"].append(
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
        key = f"mvtec_{cat}"
        for i, b_p in enumerate(bad_list[:40]):
            g_p = good_list[i % len(good_list)]
            by_source[key].append(
                DUTSample(
                    sample_id=f"{cat}_{b_p.parent.name}_{b_p.stem}",
                    dataset_source=key,  # type: ignore[arg-type]
                    template_path=g_p,
                    defective_path=b_p,
                    defect_label=b_p.parent.name,
                    px_per_mm=64.0,
                )
            )

    for k, v in by_source.items():
        if not v:
            raise RuntimeError(f"Missing samples for {k}. Run scripts/fetch_datasets.py first.")
    return by_source


def _build_wafer_fault_map(rows: int = 14, cols: int = 14) -> dict[tuple[int, int], str]:
    """Build a realistic 14x14 wafer fault map with 50 seeded faults (10 per fault mode) + 146 nominal dies."""
    fault_map: dict[tuple[int, int], str] = {}

    # 10 MECHANICAL_BACKLASH_SLIP along a horizontal X-axis streak on row 3 (cols 2..11)
    for c in range(2, 12):
        fault_map[(3, c)] = "MECHANICAL_BACKLASH_SLIP"

    # 10 MECHANICAL_STALL_JAM along right edge / corner excursion (rows 4..13, col 13)
    for r in range(4, 14):
        fault_map[(r, 13)] = "MECHANICAL_STALL_JAM"

    # 10 ILLUMINATION_DRIFT_DROP in a 2x5 contiguous block (rows 8..9, cols 1..5)
    for r in (8, 9):
        for c in range(1, 6):
            fault_map[(r, c)] = "ILLUMINATION_DRIFT_DROP"

    # 10 OPTICAL_DEFOCUS_VIBRATION in a 2x5 contiguous block (rows 11..12, cols 6..10)
    for r in (11, 12):
        for c in range(6, 11):
            fault_map[(r, c)] = "OPTICAL_DEFOCUS_VIBRATION"

    # 10 TRUE_SURFACE_DEFECT scattered realistically across the wafer
    scattered = [
        (0, 4),
        (1, 9),
        (2, 1),
        (4, 5),
        (5, 8),
        (6, 2),
        (6, 10),
        (7, 7),
        (10, 3),
        (13, 1),
    ]
    for coord in scattered:
        assert coord not in fault_map
        fault_map[coord] = "TRUE_SURFACE_DEFECT"

    assert len(fault_map) == 50
    return fault_map


def _plot_wafer_map(events: list[dict], triage_by_eid: dict[str, dict], out_path: Path, rows: int, cols: int) -> None:
    grid = np.zeros((rows, cols), dtype=int)
    pass_cnt = 0
    defect_cnt = 0
    excursion_cnt = 0

    for ev in events:
        r, c = int(ev["die_row"]), int(ev["die_col"])
        if ev["overall_pass"]:
            grid[r, c] = 1
            pass_cnt += 1
        else:
            tr = triage_by_eid.get(ev["event_id"])
            is_tool = bool(tr.get("is_tool_induced_false_defect")) if tr else (
                not ev["electrical_motion_gate_pass"] or not ev["optical_gate_pass"]
            )
            if is_tool:
                grid[r, c] = 3
                excursion_cnt += 1
            else:
                grid[r, c] = 2
                defect_cnt += 1

    total = len(events)
    raw_yield = 100.0 * pass_cnt / max(1, total)
    true_yield = 100.0 * (pass_cnt + excursion_cnt) / max(1, total)

    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    cmap = matplotlib.colors.ListedColormap(["#f0f2f6", "#2ca02c", "#d62728", "#ff7f0e"])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=3)
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    lbl_map = {1: "OK", 2: "DEF", 3: "HW"}
    for r in range(rows):
        for c in range(cols):
            val = grid[r, c]
            if val in lbl_map:
                ax.text(c, r, lbl_map[val], ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")

    ax.set_xlabel("Die Column (15 mm pitch)", fontsize=10)
    ax.set_ylabel("Die Row (15 mm pitch)", fontsize=10)
    ax.set_title(
        f"196-Die (14x14) Wafer Yield & Tool-Excursion Map\n"
        f"Raw Yield: {raw_yield:.1f}% ({pass_cnt}/{total})  |  "
        f"True Substrate Yield: {true_yield:.1f}%  |  "
        f"True Defects: {defect_cnt} (Red)  |  Tool Excursions: {excursion_cnt} (Orange)",
        fontsize=10.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_repeatability(nominal_errs: np.ndarray, out_path: Path) -> dict[str, float]:
    mean_e = float(np.mean(nominal_errs))
    std_e = float(np.std(nominal_errs, ddof=1)) if len(nominal_errs) > 1 else 0.0
    three_sigma = mean_e + 3.0 * std_e
    usl = 25.0
    cp = usl / (6.0 * std_e) if std_e > 1e-6 else 99.9
    cpk = (usl - mean_e) / (3.0 * std_e) if std_e > 1e-6 else 99.9

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.hist(nominal_errs, bins=18, color="#1f77b4", edgecolor="white", alpha=0.85, density=False, label="Nominal Dies")
    ax.axvline(mean_e, color="#17becf", linestyle="-", linewidth=2.0, label=f"Mean = {mean_e:.2f} um")
    ax.axvline(three_sigma, color="#ff7f0e", linestyle="--", linewidth=2.0, label=f"Mean + 3σ = {three_sigma:.2f} um")
    ax.axvline(usl, color="#d62728", linestyle="-.", linewidth=2.2, label="Spec USL = 25.0 um")

    ax.set_xlabel("Settled Positioning Error Norm (um)", fontsize=10)
    ax.set_ylabel("Die Count", fontsize=10)
    ax.set_title(
        f"2-Axis Stage Positioning Repeatability (n={len(nominal_errs)} Nominal Dies)\n"
        f"Mean={mean_e:.2f} um | 1σ={std_e:.2f} um | Mean+3σ={three_sigma:.2f} um | Cpk={cpk:.2f}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "n_nominal_dies": int(len(nominal_errs)),
        "mean_pos_err_um": round(mean_e, 3),
        "std_pos_err_um": round(std_e, 3),
        "mean_plus_3sigma_um": round(three_sigma, 3),
        "spec_usl_um": usl,
        "cp": round(cp, 3),
        "cpk": round(cpk, 3),
    }


def _plot_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    out_path: Path,
) -> dict[str, float]:
    labels = list(FAULT_CLASSES)
    extras = [p for p in y_pred if p not in labels]
    pred_labels = labels + (["COMPOUND_OR_UNKNOWN"] if extras else [])

    cm = np.zeros((len(labels), len(pred_labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in labels:
            r = labels.index(t)
            c = pred_labels.index(p) if p in pred_labels else pred_labels.index("COMPOUND_OR_UNKNOWN")
            cm[r, c] += 1

    # Compute macro-F1 across the 5 canonical classes
    f1s: list[float] = []
    for i, cls in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    macro_f1 = float(np.mean(f1s))
    accuracy = float(sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true)))

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(pred_labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([SHORT_LABELS[l] for l in pred_labels], fontsize=9)
    ax.set_yticklabels([SHORT_LABELS[l] for l in labels], fontsize=9)
    ax.set_xlabel("Gemini Multimodal Predicted Root Cause", fontsize=10, fontweight="bold")
    ax.set_ylabel("Seeded Physical Ground Truth", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Gemini Multimodal Fault-Triage Confusion Matrix (n={len(y_true)} Seeded Faults)\n"
        f"Overall Accuracy: {accuracy * 100:.1f}%  |  5-Class Macro-F1: {macro_f1:.3f}",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )

    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            val = cm[r, c]
            ax.text(
                c,
                r,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "#111111",
                fontsize=11,
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "n_evaluated": int(len(y_true)),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
    }


def _plot_oscilloscope_comparison(
    traces_by_mode: dict[str, list[TelemetrySampleRow]],
    out_path: Path,
) -> None:
    modes = [
        ("NOMINAL_PASS", "Nominal Pass"),
        ("MECHANICAL_BACKLASH_SLIP", "Backlash / Belt Slip"),
        ("MECHANICAL_STALL_JAM", "Stage Stall / Jam"),
        ("ILLUMINATION_DRIFT_DROP", "LED Illumination Droop"),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 8.0), sharex=True)

    for col_idx, (mode_key, title) in enumerate(modes):
        rows = traces_by_mode.get(mode_key)
        if not rows:
            continue
        t = [r.timestamp_ms for r in rows]
        pos_err = [float(np.hypot(r.pos_err_x_um, r.pos_err_y_um)) for r in rows]
        i_mot = [r.motor_current_ma for r in rows]
        i_led = [r.led_current_ma for r in rows]
        v_bus = [r.bus_voltage_v for r in rows]

        ax0 = axes[0, col_idx]
        ax0.plot(t, pos_err, color="#1f77b4", linewidth=1.8)
        ax0.axhline(25.0, color="#d62728", linestyle="--", linewidth=1.0)
        ax0.set_title(title, fontsize=10.5, fontweight="bold")
        ax0.grid(True, linestyle=":", alpha=0.45)
        if col_idx == 0:
            ax0.set_ylabel("Pos Err (um)")

        ax1 = axes[1, col_idx]
        ax1.plot(t, i_mot, color="#ff7f0e", linewidth=1.6, label="Motor mA")
        ax1.plot(t, i_led, color="#2ca02c", linewidth=1.6, label="LED mA")
        ax1.axhline(900.0, color="#d62728", linestyle="--", linewidth=0.9)
        ax1.axhline(160.0, color="#2ca02c", linestyle=":", linewidth=0.9)
        ax1.grid(True, linestyle=":", alpha=0.45)
        if col_idx == 0:
            ax1.set_ylabel("Current (mA)")
            ax1.legend(loc="upper right", fontsize=8)

        ax2 = axes[2, col_idx]
        ax2.plot(t, v_bus, color="#9467bd", linewidth=1.6)
        ax2.axhline(11.5, color="#d62728", linestyle="--", linewidth=1.0)
        ax2.set_ylim(10.6, 12.25)
        ax2.set_xlabel("Time (ms)")
        ax2.grid(True, linestyle=":", alpha=0.45)
        if col_idx == 0:
            ax2.set_ylabel("12V Rail (V)")

    fig.suptitle(
        "50 Hz Virtual Oscilloscope Comparison: Nominal vs. Seeded Electromechanical & Illumination Faults",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 196-die Phase 3 wafer qualification sweep.")
    parser.add_argument("--run-id", type=str, default="qual_196_wafer")
    parser.add_argument("--offline", action="store_true", help="Skip live Gemini API calls and use offline fallback.")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    use_live_gemini = bool(api_key) and not args.offline
    triager = GeminiFaultTriager(api_key=api_key) if use_live_gemini else None

    out_dir = ROOT_DIR / "outputs" / "runs" / args.run_id
    plots_dir = ROOT_DIR / "outputs" / "validation_plots"
    for sub in ("images", "overlays", "telemetry", "scope_plots"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    bench = SimulatedBenchController(seed=2026)
    bench.home()
    inspector = OnnxVisionInspector()
    samples_by_source = _discover_samples()
    source_cycle = ["deeppcb", "mvtec_transistor", "mvtec_grid"]
    source_cursors = defaultdict(int)

    rows, cols = 14, 14
    fault_map = _build_wafer_fault_map(rows=rows, cols=cols)

    events_dicts: list[dict] = []
    triage_dicts: list[dict] = []
    triage_by_eid: dict[str, dict] = {}
    traces_for_comparison: dict[str, list[TelemetrySampleRow]] = {}

    latencies_by_model: dict[str, list[float]] = defaultdict(list)
    nominal_pos_errs: list[float] = []
    nominal_reg_residuals: list[float] = []

    y_true_seeded: list[str] = []
    y_pred_seeded: list[str] = []
    tool_induced_correct = 0
    tool_induced_total = 0

    total_prompt_tokens = 0
    total_output_tokens = 0
    live_gemini_calls = 0
    offline_fallbacks = 0

    t_start = time.perf_counter()
    print(
        f"[Qualification Sweep] Starting 196-die (14x14) scan | "
        f"triage={'live_gemini (' + triager.model + ')' if triager else 'offline_fallback'}",
        flush=True,
    )

    for idx in range(rows * cols):
        r_i = idx // cols
        c_i = idx % cols
        fault_mode = fault_map.get((r_i, c_i), "NOMINAL_PASS")

        src_key = source_cycle[idx % len(source_cycle)]
        pool = samples_by_source[src_key]
        sample = pool[source_cursors[src_key] % len(pool)]
        source_cursors[src_key] += 1

        bundle = bench.move_and_capture(
            run_id=args.run_id,
            wafer_id="W01_QUAL",
            die_row=r_i,
            die_col=c_i,
            target_x_mm=10.0 + c_i * 15.0,
            target_y_mm=10.0 + r_i * 15.0,
            sample=sample,
            fault_mode=fault_mode,
        )

        if fault_mode not in traces_for_comparison:
            traces_for_comparison[fault_mode] = bundle.telemetry_rows

        em = evaluate_electrical_motion_gates(bundle.telemetry_rows)
        al = register_optical_pair(bundle.template_image, bundle.captured_image, px_per_mm=sample.px_per_mm)
        iq = measure_image_quality(bundle.captured_image)
        og = evaluate_optical_gates(al, iq, dataset_source=sample.dataset_source)
        vis = inspector.inspect(sample.dataset_source, al.aligned_captured, template_bgr=bundle.template_image)

        latencies_by_model[vis.model_name].append(vis.inference_latency_ms)
        overall_pass = bool(em.electrical_motion_gate_pass and og.optical_gate_pass and not vis.defect_detected)

        if fault_mode == "NOMINAL_PASS":
            nominal_pos_errs.append(em.pos_err_norm_um)
            nominal_reg_residuals.append(float(np.hypot(al.reg_dx_um, al.reg_dy_um)))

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
        ev_dict = event.to_bq_json()
        events_dicts.append(ev_dict)

        # Save telemetry CSV & scope plot for failures + first nominal reference die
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

            triage_rec = None
            if triager is not None:
                try:
                    triage_rec = triager.triage_if_failed(
                        event=event,
                        telemetry_rows=bundle.telemetry_rows,
                        captured_bgr=bundle.captured_image,
                        overlay_bgr=overlay_img,
                    )
                    live_gemini_calls += 1
                    time.sleep(0.2)
                except Exception as exc:
                    print(f"  [Warn] Gemini call failed on {bundle.event_id}: {exc}; falling back.", flush=True)
                    triage_rec = offline_deterministic_triage(event)
                    offline_fallbacks += 1
            else:
                triage_rec = offline_deterministic_triage(event)
                offline_fallbacks += 1

            if triage_rec is not None:
                tr_dict = triage_rec.to_bq_json()
                triage_dicts.append(tr_dict)
                triage_by_eid[bundle.event_id] = tr_dict
                total_prompt_tokens += int(triage_rec.prompt_tokens)
                total_output_tokens += int(triage_rec.completion_tokens)

                if fault_mode in FAULT_CLASSES:
                    y_true_seeded.append(fault_mode)
                    y_pred_seeded.append(triage_rec.root_cause_category)
                    expected_tool_induced = fault_mode != "TRUE_SURFACE_DEFECT"
                    tool_induced_total += 1
                    if bool(triage_rec.is_tool_induced_false_defect) == expected_tool_induced:
                        tool_induced_correct += 1

        if (idx + 1) % 28 == 0 or (idx + 1) == rows * cols:
            print(
                f"  Progress: {idx + 1}/{rows * cols} dies | live_gemini={live_gemini_calls} | "
                f"tokens={total_prompt_tokens + total_output_tokens}",
                flush=True,
            )

    # Persist NDJSON
    (out_dir / "inspection_events.ndjson").write_text(
        "\n".join(json.dumps(e) for e in events_dicts) + "\n", encoding="utf-8"
    )
    (out_dir / "fault_triage_reports.ndjson").write_text(
        ("\n".join(json.dumps(t) for t in triage_dicts) + "\n") if triage_dicts else "", encoding="utf-8"
    )

    # Generate validation plots
    _plot_wafer_map(events_dicts, triage_by_eid, plots_dir / "wafer_yield_map.png", rows=rows, cols=cols)
    rep_stats = _plot_repeatability(np.array(nominal_pos_errs, dtype=float), plots_dir / "repeatability_3sigma_cpk.png")
    cm_stats = _plot_confusion_matrix(y_true_seeded, y_pred_seeded, plots_dir / "triage_confusion_matrix.png")
    _plot_oscilloscope_comparison(traces_for_comparison, plots_dir / "oscilloscope_fault_comparison.png")

    elapsed_s = time.perf_counter() - t_start
    pass_count = sum(1 for e in events_dicts if e["overall_pass"])
    fail_count = len(events_dicts) - pass_count
    nominal_pass_rate = (
        sum(1 for e in events_dicts if e["sim_ground_truth_fault"] == "NOMINAL_PASS" and e["overall_pass"])
        / max(1, sum(1 for e in events_dicts if e["sim_ground_truth_fault"] == "NOMINAL_PASS"))
    )
    seeded_detection_rate = (
        sum(1 for e in events_dicts if e["sim_ground_truth_fault"] != "NOMINAL_PASS" and not e["overall_pass"])
        / max(1, sum(1 for e in events_dicts if e["sim_ground_truth_fault"] != "NOMINAL_PASS"))
    )

    summary = {
        "run_id": args.run_id,
        "wafer_id": "W01_QUAL",
        "grid_shape": [rows, cols],
        "total_dies": len(events_dicts),
        "overall_pass_count": pass_count,
        "overall_fail_count": fail_count,
        "raw_yield_pct": round(100.0 * pass_count / len(events_dicts), 2),
        "nominal_pass_rate_pct": round(100.0 * nominal_pass_rate, 2),
        "seeded_fault_detection_rate_pct": round(100.0 * seeded_detection_rate, 2),
        "repeatability": rep_stats,
        "mean_nominal_reg_residual_um": round(float(np.mean(nominal_reg_residuals)), 3),
        "onnx_cpu_latency_ms": {
            m: {
                "mean_ms": round(float(np.mean(vals)), 2),
                "p95_ms": round(float(np.percentile(vals, 95)), 2),
                "count": len(vals),
            }
            for m, vals in latencies_by_model.items()
        },
        "triage_evaluation": {
            **cm_stats,
            "tool_induced_binary_accuracy": round(
                tool_induced_correct / max(1, tool_induced_total), 4
            ),
            "live_gemini_calls": live_gemini_calls,
            "offline_fallbacks": offline_fallbacks,
            "gemini_model": triager.model if triager else "offline_fallback",
            "total_prompt_tokens": total_prompt_tokens,
            "total_output_tokens": total_output_tokens,
            "total_tokens": total_prompt_tokens + total_output_tokens,
        },
        "elapsed_seconds": round(elapsed_s, 2),
    }

    (plots_dir / "qualification_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n[Qualification Summary]")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
