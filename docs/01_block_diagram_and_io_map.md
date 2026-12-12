# 01 — System Block Diagram, Architecture & I/O Mapping

> **Document Purpose:** Hardware/software interface control document (ICD) mirroring KLA Services Engineering prototype bring-up standards. Defines the deterministic-vs-AI architectural boundary, electromechanical signal chain, and drop-in physical I/O map (`BenchControllerProtocol` ↔ ESP32-S3 / TMC2209 / INA219 / USB UVC camera).

---

## 1. End-to-End System Block Diagram

```mermaid
flowchart LR
    subgraph BENCH["1. Electromechanical & Optical Bench (HAL)"]
        PSU["12V 5A Bench PSU<br/>+ Star GND Bus"]
        MCU["ESP32-S3 Motion & DAQ<br/>(50 Hz Telemetry Loop)"]
        DRV["2x TMC2209 Drivers<br/>(16x Microstep, 0.625 um/ustep)"]
        STAGE["2-Axis NEMA-17 Stage<br/>(TR8x2 Lead Screw)"]
        ENC["2x Optical Quadrature<br/>Encoders (0.5 um/count)"]
        INA["2x INA219 I2C Monitors<br/>(0x40 Motor, 0x41 LED)"]
        LED["20 kHz PWM MOSFET<br/>+ 12V LED Ring Light"]
        CAM["USB3 UVC Global-Shutter<br/>Inspection Camera"]

        PSU --> DRV
        PSU --> INA
        INA --> LED
        MCU -->|"STEP/DIR/EN"| DRV
        DRV --> STAGE
        STAGE -.->|"Mechanical Coupling"| ENC
        ENC -->|"A/B/Z 3.3V"| MCU
        INA -->|"I2C 400 kHz"| MCU
        MCU -->|"20 kHz PWM"| LED
        MCU -->|"HW Trigger"| CAM
    end

    subgraph METRO["2. Deterministic Metrology (Zero ML Imports)"]
        GATES["Electrical & Motion Gates<br/>(PosErr <= 25 um, I_mot <= 900 mA,<br/>V_bus >= 11.5 V, I_led >= 160 mA)"]
        ALIGN["Subpixel Registration<br/>(phaseCorrelate + ECC Refinement)"]
        IQ["Optical Quality Gates<br/>(Mean Luma >= 75, Laplacian Floor)"]
    end

    subgraph AI["3. Edge ONNX Vision + Failure-Gated Gemini Triage"]
        ONNX["CPU ONNX Runtime<br/>(DeepPCB YOLOv8n +<br/>MVTec PatchCore)"]
        GEMINI["Gemini 3.5 Flash<br/>Multimodal Root-Cause Triager<br/>(JSON Schema + Token Budget)"]
    end

    subgraph GCP["4. Scale-to-Zero Google Cloud (us-central1)"]
        GCS["Cloud Storage<br/>(Failed Artifacts, 30d TTL)"]
        BQ["BigQuery<br/>(Partitioned/Clustered,<br/>FREE NDJSON Batch Loads)"]
        CR["Cloud Run Dashboard<br/>(min=0, max=1, Streamlit)"]
    end

    MCU -->|"USB-CDC 115200 bps<br/>50 Hz CSV Frames"| GATES
    CAM -->|"Aligned / Captured Frame"| ALIGN
    ALIGN --> IQ
    ALIGN --> ONNX
    GATES -->|"Fail Gate?"| GEMINI
    IQ -->|"Fail Gate?"| GEMINI
    ONNX -->|"Defect Detected?"| GEMINI
    GATES --> BQ
    ONNX --> BQ
    GEMINI --> BQ
    GEMINI --> GCS
    BQ --> CR
    GCS --> CR
```

---

## 2. Deterministic vs. AI Responsibility Boundary

A core reliability invariant in semiconductor metrology is **never allowing a stochastic neural network to override a hard physical/electrical specification**:

| Layer | Module | Deterministic? | Hard Spec / Role |
| :--- | :--- | :--- | :--- |
| **Bench HAL** | `src/bench/hal.py`, `simulator.py`, `serial_driver.py` | Yes | Commands 2-axis moves, streams 50 Hz synchronized telemetry (`timestamp_ms`, encoder positions, INA219 rail/current, LED PWM, hardware trigger). |
| **Electrical & Motion Gates** | `src/metrology/signal_gates.py` | **Strictly Yes** (AST-verified 0 ML imports) | Enforces `pos_err_norm_um <= 25.0`, `settling_rms_um <= 15.0`, `peak_motor_current_ma <= 900.0`, `min_bus_voltage_v >= 11.5`, `mean_led_current_ma >= 160.0`. |
| **Optical Metrology** | `src/metrology/alignment.py`, `image_quality.py` | **Strictly Yes** (AST-verified 0 ML imports) | OpenCV `phaseCorrelate` + `findTransformECC` subpixel alignment (`<0.01 px` residual on clean shifts), NCC score, mean luma (`>= 75.0`), Laplacian focus variance. |
| **Edge Vision** | `src/vision/onnx_inspector.py` | Trained ML (Frozen ONNX) | Runs Colab-trained `deeppcb_yolov8n.onnx` and `mvtec_patchcore_{transistor,grid}.onnx` on CPU to localize surface/component anomalies. |
| **Multimodal Triage** | `src/triage/gemini_triage.py` | AI (Failure-Gated Only) | Triggered **only when `overall_pass == False`**. Correlates optical frames + overlay + 50 Hz CSV to distinguish `TRUE_SURFACE_DEFECT` from tool-induced false defects (`is_tool_induced_false_defect`). |

---

## 3. Microcontroller Pinout & Hardware I/O Map (ESP32-S3 DevKitC-1)

This I/O map matches the ASCII/JSON serial protocol implemented in [`src/bench/serial_driver.py`](../src/bench/serial_driver.py) (`HOME`, `MOVE X=<mm> Y=<mm> PWM=<pct>`).

| Subsystem | Signal Name | ESP32-S3 GPIO | Direction | Electrical Level / Bus | Notes / Protection |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **X-Axis Stepper (TMC2209 #1)** | `X_STEP` | `GPIO 4` | Output | 3.3 V CMOS | 16x microstep (`0.625 um/ustep` on TR8x2) |
| **X-Axis Stepper (TMC2209 #1)** | `X_DIR` | `GPIO 5` | Output | 3.3 V CMOS | Direction select |
| **X-Axis Stepper (TMC2209 #1)** | `X_EN_N` | `GPIO 6` | Output | 3.3 V Active-Low | 10 kΩ pull-up to 3.3 V (safe power-on disable) |
| **Y-Axis Stepper (TMC2209 #2)** | `Y_STEP` | `GPIO 7` | Output | 3.3 V CMOS | 16x microstep (`0.625 um/ustep` on TR8x2) |
| **Y-Axis Stepper (TMC2209 #2)** | `Y_DIR` | `GPIO 15` | Output | 3.3 V CMOS | Direction select |
| **Y-Axis Stepper (TMC2209 #2)** | `Y_EN_N` | `GPIO 16` | Output | 3.3 V Active-Low | 10 kΩ pull-up to 3.3 V |
| **X-Axis Optical Encoder** | `ENC_X_A` / `ENC_X_B` | `GPIO 17` / `GPIO 18` | Input (PCNT) | 3.3 V (5 V tolerant divider) | Hardware PCNT quadrature decoding (`0.5 um/count`) |
| **Y-Axis Optical Encoder** | `ENC_Y_A` / `ENC_Y_B` | `GPIO 8` / `GPIO 9` | Input (PCNT) | 3.3 V (5 V tolerant divider) | Hardware PCNT quadrature decoding (`0.5 um/count`) |
| **Home Limit Switches** | `LIM_X_MIN` / `LIM_Y_MIN` | `GPIO 10` / `GPIO 11` | Input (Pull-up) | 3.3 V Normally-Closed (NC) | Fail-safe open-wire detection |
| **INA219 Telemetry Bus** | `I2C_SDA` / `I2C_SCL` | `GPIO 21` / `GPIO 22` | Bidir (I2C) | 3.3 V, 400 kHz Fast Mode | `0x40` = Motor 12 V rail; `0x41` = LED 12 V rail; 4.7 kΩ pull-ups |
| **LED Ring Light Driver** | `LED_PWM_OUT` | `GPIO 12` | Output (LEDC) | 3.3 V → IRLZ44N Gate | 20 kHz PWM (flicker-free for 1/500 s camera exposure); 100 Ω gate resistor + 10 kΩ pull-down |
| **Camera Strobe / Trigger** | `CAM_TRIG_OUT` | `GPIO 13` | Output | 3.3 V Active-High Pulse | 5 ms pulse asserted during `CAPTURE` phase (synchronized with `trigger_active=1` in CSV) |
| **Emergency Stop Interlock** | `ESTOP_N` | `GPIO 14` | Input (IRQ) | 3.3 V NC Loop | Hardware-coupled to TMC2209 `EN_N` gate |
| **Host Interface** | `USB-CDC` | Native USB | Bidir | 115200 bps / Full-Speed USB | Streams 50 Hz CSV telemetry rows to Python HAL |

---

## 4. Serial Protocol Contract (`SerialHardwareController`)

1. **Homing:** Host sends `HOME\n` → MCU drives X/Y toward NC limit switches, zeroes PCNT counters, replies `OK HOMED\n`.
2. **Move & Capture:** Host sends `MOVE X=40.000 Y=25.000 PWM=80.0\n` → MCU executes trapezoidal S-curve move, samples PCNT + both INA219 sensors at **50 Hz (20 ms)**, asserts `CAM_TRIG_OUT` after settle, and emits one JSON/CSV line per sample until `DONE\n`.
3. **Zero-Refactor Swap:** Both `SimulatedBenchController` and `SerialHardwareController` implement `BenchControllerProtocol` (`src/bench/hal.py`), so the metrology, ONNX vision, Gemini triage, and BigQuery sync layers require zero code changes when moving from simulation to physical bench hardware.
