# 03 — Bench Test Procedures (SOPs) & Phase 3 Qualification Results

> **Document Purpose:** Standard Operating Procedures (SOPs) for electromechanical bench verification, optical alignment bring-up, and automated wafer qualification—followed by the verified Phase 3 (`196-die / 14×14`) qualification report.

---

## 1. Pre-Power-On & Electrical Verification SOPs

### SOP-01: 12 V Power Rail, Fuse & Ripple Check
- **Equipment:** Benchtop DMM, 100 MHz Oscilloscope (10x probe, AC-coupled 20 MHz bandwidth limit), 12 V 5 A PSU.
- **Procedure:**
  1. Disconnect TMC2209 `VMOT` JST-XH harnesses. Verify continuity between `PGND` and star ground (`< 0.2 Ω`) and open circuit (`> 100 kΩ`) between `12V_BUS` and `GND`.
  2. Power on 12 V PSU. Measure `V_BUS` at the distribution block: **Pass:** `11.90 V – 12.15 V`, AC ripple `< 50 mVpp`.
  3. Verify `5V_LOGIC` buck output (`4.95 V – 5.10 V`) and ESP32-S3 `3V3` rail (`3.25 V – 3.35 V`).
  4. Verify INA219 I2C enumeration at `0x40` (Motor rail) and `0x41` (LED rail) via `i2cdetect`.

### SOP-02: Quadrature Encoder Phase & Homing Check
- **Equipment:** Oscilloscope (CH1=`ENC_X_A`, CH2=`ENC_X_B`), Python CLI (`SerialHardwareController`).
- **Procedure:**
  1. Command `+1.000 mm` X-axis jog (`1,600` microsteps at `0.625 µm/ustep`).
  2. Verify CH1 leads CH2 by `90° ± 15°` on oscilloscope and PCNT increments by `2,000 ± 4` counts (`0.5 µm/count`).
  3. Trigger NC limit switch manually; verify immediate motion halt and `OK HOMED` status.

### SOP-03: 20 kHz LED PWM Illumination Sweep
- **Equipment:** Oscilloscope (CH1=`LED_PWM_OUT`), INA219 `0x41` telemetry stream, calibrated gray target.
- **Procedure:**
  1. Sweep PWM duty cycle `20% → 40% → 60% → 80% → 100%`.
  2. Confirm `f_PWM = 20.0 kHz ± 0.5%` (zero camera shutter banding).
  3. At nominal `80%` PWM, verify `mean_led_current_ma` in `[232, 248] mA` (hard gate floor `>= 160 mA`) and nominal frame `mean_luma >= 55.0`.

### SOP-04: Optical Subpixel Registration & Repeatability Qualification
- **Command:** `uv run python scripts/run_qualification_sweep.py`
- **Acceptance Criteria:**
  - Nominal 2-axis positioning repeatability (`Mean + 3σ`) `< 25.0 µm` (`Cpk >= 1.33`).
  - Subpixel ECC optical registration residual on clean shifts `< 0.25 px` (verified in `tests/test_metrology.py`).
  - `100%` detection rate across all 5 seeded physical/surface fault modes.
  - Strictly `0` ML/AI imports inside `src/metrology/` (AST-enforced in `tests/test_metrology.py`).

---

## 2. Phase 3 Automated Qualification Report (`qual_196_wafer`)

Executed across a **196-die (`14×14`) wafer (`W01_QUAL`)** combining **DeepPCB**, **MVTec AD `transistor`**, and **MVTec AD `grid`** with Colab-trained CPU ONNX models and live **`gemini-3.5-flash`** multimodal triage (`outputs/validation_plots/qualification_summary.json`).

### 2.1 Motion Repeatability & Process Capability (`n = 146` Nominal Dies)

| Metric | Measured Value | Hard Specification | Status |
| :--- | :---: | :---: | :---: |
| Nominal Positioning Error Mean | **1.673 µm** | — | PASS |
| Nominal Positioning Error 1σ | **0.656 µm** | — | PASS |
| **Nominal Mean + 3σ Repeatability** | **3.641 µm** | `<= 25.0 µm` | **PASS** |
| Process Capability (`Cp` / `Cpk`) | **6.35 / 11.85** | `>= 1.33` | **PASS** |
| Mean Optical ECC Registration Residual | **1.316 µm** | `<= 35.0 µm` | **PASS** |

![Repeatability Histogram](../outputs/validation_plots/repeatability_3sigma_cpk.png)

### 2.2 Edge CPU ONNX Model Latency (MacBook Air CPU, `onnxruntime`)

| Model | Dataset | Samples | Mean Latency | P95 Latency |
| :--- | :--- | :---: | :---: | :---: |
| `deeppcb_yolov8n.onnx` | DeepPCB (`640×640`) | 66 | **76.53 ms** | **93.81 ms** |
| `mvtec_patchcore_transistor.onnx` | MVTec `transistor` (`256×256`) | 65 | **188.62 ms** | **218.60 ms** |
| `mvtec_patchcore_grid.onnx` | MVTec `grid` (`256×256`) | 65 | **221.01 ms** | **270.72 ms** |

### 2.3 Wafer Yield Separation & Live Gemini Triage Metrics

| Metric | Measured Result | Notes |
| :--- | :---: | :--- |
| Total Dies Inspected | **196** (`14×14`) | 146 nominal + 50 seeded faults (10 per class) |
| Seeded Fault Detection Rate | **100.0%** (`50/50`) | Zero escaped physical or surface faults |
| Nominal First-Pass Rate | **86.99%** (`127/146`) | 19 marginal ONNX border scores on nominal dies |
| Live `gemini-3.5-flash` Calls | **69 / 69** (`0` fallbacks) | Failure-gated only (`386,905` total tokens) |
| **Tool-Induced vs. True Defect Accuracy** | **100.0%** (`50/50`) | Zero false wafer scraps; zero missed tool excursions |
| 5-Class Root-Cause Accuracy / Macro-F1 | **84.0% / 0.810** | `100%` on 4/5 classes (see Fault Log #05 for vibration overlap) |

![Wafer Yield Map](../outputs/validation_plots/wafer_yield_map.png)
