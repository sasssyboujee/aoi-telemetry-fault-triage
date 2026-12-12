# 04 — Fault-Isolation, Root-Cause & Bring-Up Engineering Log

> **Document Purpose:** KLA Services-style 8D fault-isolation catalog covering both (A) the 5 bench-level electromechanical/optical failure signatures triaged by the system, and (B) real hardware/software/ML integration bugs discovered and resolved during prototype bring-up and Phase 3 qualification.

---

## Part A — Bench Electromechanical & Optical Fault Signature Matrix

![50 Hz Virtual Oscilloscope Comparison](../outputs/validation_plots/oscilloscope_fault_comparison.png)

| Fault Mode | Deterministic Trigger Signature | Optical Manifestation | Primary Subsystem | Corrective Action |
| :--- | :--- | :--- | :--- | :--- |
| **`TRUE_SURFACE_DEFECT`** | All electrical & motion gates PASS (`pos_err < 25 µm`, `I_mot < 900 mA`, `V_bus >= 11.5 V`, `I_led >= 160 mA`, `luma >= 55`). ONNX vision flags localized anomaly. | Localized PCB trace defect (open/short/mousebite/spur/pinhole/spurious copper) or component defect (bent/cut lead, misplaced case, broken grid strand). | `DUT_SURFACE` | Quarantine die in wafer yield map; do **not** take inspection tool offline. Escalate to upstream process owner if spatial cluster repeats. |
| **`MECHANICAL_BACKLASH_SLIP`** | `pos_err_norm_um` spikes to `115–255 µm` (`> 25 µm`) while `peak_motor_current_ma` remains nominal (`540–670 mA`) and `V_bus >= 11.5 V`. | Global rigid XY translation shift matching encoder lag (`reg_dx_um`, `reg_dy_um`). | `MOTION_STAGE` | Inspect/tighten NEMA-17 shaft coupler set screws and anti-backlash brass lead-screw nut; re-home and run 20-cycle repeatability SOP. |
| **`MECHANICAL_STALL_JAM`** | `peak_motor_current_ma` surges to `1,220–1,520 mA` (`> 900 mA`), `min_bus_voltage_v` sags `< 11.45 V` across 0.45 Ω harness, encoder freezes (`pos_err > 600 µm`). | Severe frame misalignment / frozen FOV prior to target die. | `MOTION_STAGE` / `POWER_DISTRIBUTION` | Disable `VMOT`, inspect linear rail/lead screw for foreign debris or lubrication starvation, check TMC2209 thermal foldback and XT60 contact resistance. |
| **`ILLUMINATION_DRIFT_DROP`** | `led_pwm_cmd_pct` stays nominal (`80%`) while INA219 `0x41` reports `mean_led_current_ma = 42–74 mA` (`< 160 mA`) and `mean_luma < 55`. | Globally dark, low-SNR frame causing degraded defect contrast. | `ILLUMINATION_MODULE` | Probe IRLZ44N gate PWM (`20 kHz`) and drain-source drop; check JST-PH LED harness for high-resistance crimp or thermal LED string degradation. |
| **`OPTICAL_DEFOCUS_VIBRATION`** | `settling_rms_um` exceeds `15 µm` (`~34–40 µm` underdamped ringing) during `SETTLE`/`CAPTURE`; `laplacian_sharpness` collapses `> 65%`. | Uniform edge blur / loss of high-frequency trace and lead contrast. | `OPTICS_Z_MOUNT` | Lock Z-axis camera mount collar, inspect isolation dampers, extend post-move settle dwell by `+100 ms`, and re-run Z-focus sharpness sweep. |

---

## Part B — Live Gemini 3.5 Flash Triage Confusion Analysis (`n = 50` Seeded Faults)

![Gemini Multimodal Confusion Matrix](../outputs/validation_plots/triage_confusion_matrix.png)

- **100% (`10/10`) exact accuracy** on `TRUE_SURFACE_DEFECT`, `MECHANICAL_BACKLASH_SLIP`, `MECHANICAL_STALL_JAM`, and `ILLUMINATION_DRIFT_DROP`.
- **100% (`50/50`) binary accuracy** on `is_tool_induced_false_defect` — every single tool excursion was separated from true substrate defects without a single false scrap.
- **Root Cause of `OPTICAL_DEFOCUS_VIBRATION` Overlap (`2/10` exact, `8/10` → `MECHANICAL_BACKLASH_SLIP`):** Underdamped `34 µm` settling ringing produces a transient `~38.8 µm` instantaneous `pos_err_norm_um` during `CAPTURE` alongside nominal motor current (`< 900 mA`). On MVTec `transistor`/`grid` frames whose natural texture Laplacian variance is low (`~23–45`), Gemini weighted `pos_err_norm_um > 25 µm` + nominal current toward `MECHANICAL_BACKLASH_SLIP`. **Next Revision Corrective Action:** Add a relative sharpness drop ratio (`laplacian_sharpness / golden_template_sharpness`) to the deterministic summary so defocus is unambiguous even on low-texture substrates.

---

## Part C — Prototype Bring-Up & Integration Issue Log (Real Issues Solved)

| ID | Phase | Symptom | Root Cause | Corrective Action | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FI-01** | Data Acquisition | Official MVTec AD `mydrive.ch` archive returned HTTP 404. | Upstream host migrated/retired direct tar links. | Switched `scripts/fetch_datasets.py` to pull `Voxel51/mvtec-ad` from Hugging Face and reconstruct canonical MVTec `train/test/ground_truth` trees with 1-to-1 mask pairing. | `fetch_datasets.py --verify` passed: 655 images, **0 missing masks**. |
| **FI-02** | Deterministic Metrology | `cv2.phaseCorrelate` showed `0.32 px` residual error on synthetic shifted frames (exceeding `< 0.25 px` test spec). | Hann-windowed FFT phase correlation has subpixel bias on high-contrast binary PCB edges. | Added `cv2.findTransformECC` (`MOTION_TRANSLATION`) subpixel refinement initialized from `phaseCorrelate` with `cv2.error` fallback. | `test_subpixel_registration_accuracy` passed with `< 0.003 px` residual. |
| **FI-03** | Colab T4 Training | `anomalib` PatchCore training crashed on Colab with `RecursionError` inside `tqdm`/`rich.FileProxy`. | Nested Rich/IPykernel stdout proxy recursion in `anomalib` 2.x progress bar on Python 3.13 Colab runtime. | Set `os.environ['TQDM_DISABLE'] = '1'`, `Engine(max_epochs=1, enable_progress_bar=False)`, and `dynamo=False` on `torch.onnx.export`. | All 3 production `.onnx` models exported cleanly (`deeppcb_yolov8n`, `mvtec_patchcore_{transistor,grid}`). |
| **FI-04** | ONNX Calibration | Raw `PatchcoreModel` ONNX outputs scored `10.6–18.2` (unnormalized L2 feature distances) instead of `[0, 1]`, triggering 100% false positives against `0.55` threshold. | Exporting inner `model.model` strips `anomalib`'s post-processor min-max normalizer. | Calibrated empirical good-vs-defective L2 thresholds (`13.10` transistor, `10.55` grid) in `models/calibration_thresholds.json` and added dynamic heatmap normalization in `OnnxVisionInspector`. | `test_onnx_inference.py` passed; CPU latency `76–221 ms`. |
| **FI-05** | Phase 3 Qualification (Run 1) | 65/81 failures fell back to offline rules (`Prompt token count ~8,050 > 8,000` guard), and 12 nominal `mvtec_transistor` frames tripped `min_mean_luma=75.0` (`mean_luma ~73`). | Two `640 px` PNGs + 35 CSV rows sat 50–300 tokens above the 8,000-token guard; `mvtec_transistor` has a dark studio background. | Compacted Gemini payload to `512 px` PNGs + `20` strided CSV rows + `10,000`-token guard (`~5.6k` tokens/call) and calibrated `min_mean_luma` to `55.0`. | Re-ran 196-die sweep: **69/69 live Gemini calls (0 fallbacks)**, nominal pass rate jumped `78.8% → 87.0%`, tool-vs-defect accuracy reached **100.0%**. |
