# KLA Automated Optical Inspection (AOI) & Electromechanical Telemetry Fault-Triage System

[![Live Cloud Run Console](https://img.shields.io/badge/Cloud%20Run-Live%20Dashboard-4285F4?logo=googlecloud&logoColor=white)](https://kla-aoi-dashboard-l47wepkpfa-uc.a.run.app)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![ONNX Runtime](https://img.shields.io/badge/Edge%20Vision-ONNX%20Runtime-005CED)](src/vision/onnx_inspector.py)
[![Gemini 3.5 Flash](https://img.shields.io/badge/Multimodal%20Triage-Gemini%203.5%20Flash-8E75B2)](src/triage/gemini_triage.py)

An end-to-end semiconductor & electronics **Automated Optical Inspection (AOI) and Electromechanical Fault-Triage** prototype tailored to **KLA Services Engineering** (electromechanical integration, bench test automation, deterministic optical metrology, edge CV, root-cause fault isolation, and cloud telemetry analytics).

> **Live Scale-to-Zero Dashboard (Google Cloud Run, `us-central1`):**
> **https://kla-aoi-dashboard-l47wepkpfa-uc.a.run.app**

---

## Why This Matters in Semiconductor Inspection

In high-volume wafer/die/PCB inspection, **not every optical failure is a bad substrate**. A loose shaft coupler (backlash slip), linear rail jam (motor stall + 12 V bus sag), failing LED ring driver (illumination droop), or loose Z-mount (vibration defocus) all look like "defects" to a naive vision model—causing costly false scrap or masking tool degradation.

This system solves that by **synchronizing 50 Hz electromechanical bench telemetry with optical inspection frames** and strictly separating **deterministic metrology** from **AI vision & multimodal root-cause triage**:

1. **Deterministic Electromechanical & Optical Metrology (`src/metrology/`):** AST-verified **zero ML imports**. Enforces hard electrical/motion/optical specs (positioning error `<= 25 µm`, settling RMS `<= 15 µm`, motor current `<= 900 mA`, 12 V rail `>= 11.5 V`, LED current `>= 160 mA`, mean luma `>= 55`, subpixel `phaseCorrelate` + ECC alignment).
2. **Colab-Trained Edge ONNX Vision (`src/vision/`):** Runs `deeppcb_yolov8n.onnx` (DeepPCB) and `mvtec_patchcore_{transistor,grid}.onnx` (MVTec AD) locally on CPU via `onnxruntime`.
3. **Failure-Gated Multimodal Gemini Triage (`src/triage/`):** Invoked **only when `overall_pass == False`**. Feeds the captured frame, aligned anomaly overlay, deterministic metrology summary, and 50 Hz CSV trace to **`gemini-3.5-flash`** (`google-genai` with strict Pydantic JSON schema + `count_tokens()` preflight guard + TPM pacing) to output structured root-cause diagnoses and field-service corrective actions.
4. **Scale-to-Zero Google Cloud Backend (`us-central1`):** Cloud Storage (30-day lifecycle, failure artifacts only) + partitioned/clustered BigQuery (**FREE NDJSON batch load jobs**, \$0 streaming inserts) + Cloud Run Streamlit console (`--min-instances=0 --max-instances=1`).

---

## Verified Phase 3 Qualification Results (`196-Die / 14×14 Wafer Sweep`)

| Verification Metric | Verified Result | Target / Spec |
| :--- | :---: | :---: |
| **Stage Positioning Repeatability (`n=146` nominal)** | **Mean = 1.673 µm, Mean + 3σ = 3.641 µm** | `<= 25.0 µm` (`Cpk = 11.85`) |
| **Subpixel Optical Registration Residual** | **1.316 µm** mean (`< 0.003 px` clean shift) | `<= 35.0 µm` / `< 0.25 px` |
| **Seeded Fault Detection Rate (`50/50` faults)** | **100.0%** | `100%` |
| **Tool-Induced vs. True Defect Separation** | **100.0%** (`50/50` via live `gemini-3.5-flash`) | `>= 95%` |
| **5-Class Multimodal Root-Cause Accuracy / Macro-F1** | **84.0% / 0.810** (`100%` on 4/5 classes) | `69/69` live calls (`0` fallbacks) |
| **CPU ONNX Latency (DeepPCB / Transistor / Grid)** | **76.5 ms / 188.6 ms / 221.0 ms** | Real-time bench inspection |
| **Automated Test Suite (`uv run pytest -v`)** | **14 / 14 passed** | Includes AST zero-ML check & live Gemini smoke test |

![196-Die Wafer Yield & Tool-Excursion Map](outputs/validation_plots/wafer_yield_map.png)

---

## System Architecture

```mermaid
flowchart LR
    A["2-Axis Bench HAL<br/>(Simulator / ESP32-S3 Serial)<br/>50 Hz Telemetry + Optical Frame"] --> B["Deterministic Metrology<br/>(Zero ML Imports)<br/>Electrical, Motion & ECC Optical Gates"]
    B --> C["CPU ONNX Vision<br/>DeepPCB YOLOv8n +<br/>MVTec PatchCore"]
    B --> D{"overall_pass?"}
    C --> D
    D -- "PASS" --> E["BigQuery NDJSON Batch Load<br/>($0 Streaming Cost)"]
    D -- "FAIL" --> F["Gemini 3.5 Flash Multimodal Triage<br/>(Frames + 50 Hz CSV -> Pydantic JSON)"]
    F --> G["GCS Failure Artifacts<br/>(30d Lifecycle)"]
    F --> E
    E --> H["Cloud Run Streamlit Console<br/>(min=0, max=1, us-central1)"]
    G --> H
```

---

## KLA Services Engineering Documentation Package

| Document | Contents |
| :--- | :--- |
| [01_block_diagram_and_io_map.md](docs/01_block_diagram_and_io_map.md) | End-to-end block diagram, deterministic-vs-AI boundary, ESP32-S3/TMC2209/INA219/encoder pinout & serial protocol |
| [02_hardware_bom_and_wiring.md](docs/02_hardware_bom_and_wiring.md) | ~\$65–\$92 physical upgrade BOM, 12 V/5 V/3.3 V power & current budget, star grounding & JST/XT60 connector spec |
| [03_bench_test_procedures.md](docs/03_bench_test_procedures.md) | Electrical/encoder/PWM/repeatability SOPs + full Phase 3 `196-die` qualification report & plots |
| [04_fault_isolation_log.md](docs/04_fault_isolation_log.md) | 8D fault signature matrix, oscilloscope comparisons, live Gemini confusion analysis, and real bring-up bug log |

---

## Quick Start

```bash
# 1. Install dependencies (Python 3.12 via uv)
uv sync --extra dev

# 2. Fetch & verify datasets (DeepPCB + MVTec AD transistor & grid)
uv run python scripts/fetch_datasets.py --verify

# 3. Run unit, physics, metrology (AST zero-ML), ONNX, and live Gemini tests
uv run pytest -v

# 4. Run 196-die Phase 3 qualification sweep & generate validation plots
uv run python scripts/run_qualification_sweep.py

# 5. Launch local dashboard (or sync to GCP + open Cloud Run URL)
uv run streamlit run app/dashboard.py
uv run python scripts/sync_to_gcp.py --run-dir outputs/runs/qual_196_wafer
```

---

## Dataset Attribution & Licensing

- **DeepPCB:** Tang et al., *"On-line PCB Defect Detector On A New PCB Defect Dataset"* (`tangsanli5201/DeepPCB`, MIT License).
- **MVTec AD (`transistor` & `grid`):** Bergmann et al., *MVTec Anomaly Detection Dataset* (sourced via `Voxel51/mvtec-ad`), licensed under **CC BY-NC-SA 4.0** (non-commercial research/portfolio use).
