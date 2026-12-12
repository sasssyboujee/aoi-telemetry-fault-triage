# 02 — Hardware Bill of Materials (BOM), Power Budget & Wiring Specification

> **Document Purpose:** Practical physical-upgrade engineering package enabling this simulated bench to be assembled on an optical breadboard for ~\$65–\$85 (excluding host laptop and existing UVC camera). Structured to mirror KLA Services Engineering electromechanical integration standards.

---

## 1. Prototype Bench Bill of Materials (BOM)

| Item | Subsystem | Part / Specification | Qty | Unit Cost (USD) | Ext. Cost (USD) | Interface / Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | Motion / DAQ MCU | ESP32-S3-DevKitC-1 (N8R8, dual hardware PCNT + USB-CDC) | 1 | \$10.00 | \$10.00 | 50 Hz telemetry + STEP/DIR/PWM |
| 2 | Stepper Drivers | TMC2209 v1.2 SilentStepStick (16x microstep, UART/DIR) | 2 | \$4.50 | \$9.00 | 12 V VMOT, 1.2 A RMS cap, heatsink |
| 3 | Stepper Actuators | NEMA-17 42x40 mm, 1.8° (200 steps/rev), 1.5 A/phase | 2 | \$9.50 | \$19.00 | Coupled to TR8x2 lead screw (0.625 µm/ustep) |
| 4 | Position Feedback | 600 PPR Optical Rotary Quadrature Encoder (2400 CPR 4x) | 2 | \$11.00 | \$22.00 | Coupled to lead screw shaft; ~0.83 µm (0.5 µm w/ 1000 PPR linear strip) |
| 5 | Power/Current DAQ | INA219 High-Side I2C Current/Voltage Sensor (0.1 Ω shunt) | 2 | \$2.50 | \$5.00 | `0x40` (Motor bus) & `0x41` (LED ring bus) |
| 6 | Illumination | 12 V White Coaxial/Ring LED Array (300 mA max) + IRLZ44N MOSFET | 1 | \$7.00 | \$7.00 | Driven at 20 kHz PWM (`LED_PWM_OUT`) + 1N5819 flyback |
| 7 | Power Supply | 12 V DC, 5 A Regulated Bench/Brick PSU (Ripple < 50 mVpp) | 1 | \$12.00 | \$12.00 | XT60 input + 5 A blade fuse + TVS diode |
| 8 | Buck Regulator | LM2596 / MP1584 12 V → 5 V 2 A Step-Down Module | 1 | \$2.00 | \$2.00 | Powers ESP32-S3 VIN and encoder logic rail |
| 9 | Interconnects | JST-XH (4-pin motor/encoder), XT60 (12 V main), 18/22 AWG wire | 1 lot | \$6.00 | \$6.00 | Color-coded harness + strain relief |
| | | **Total Physical Upgrade BOM (Excl. Mechanical Frame & USB Camera)** | | | **\$92.00** | *(~\$65 if reusing standard lab 12 V PSU & NEMA-17s)* |

---

## 2. Power Distribution & Current Budget

| Rail | Source | Load Subsystem | Nominal Current | Peak / Fault Current | Spec / Margin |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **12 V Main (`V_BUS`)** | 12 V 5 A PSU | 2x TMC2209 + NEMA-17 (hold / slew / stall) | 180 mA (hold) / 620 mA (slew) | 1,520 mA (single-axis stall) | Harness `R = 0.45 Ω` → nominal sag `< 0.30 V`; stall sag `> 0.68 V` (`V_BUS < 11.5 V` trips gate) |
| **12 V Aux (`V_LED`)** | 12 V 5 A PSU via INA219 `0x41` | LED Ring Light @ 80% PWM | 240 mA | 300 mA (100% PWM) | Hard gate: `160 mA <= I_LED <= 340 mA` |
| **5 V Logic** | MP1584 Buck (from 12 V) | ESP32-S3 + 2x Optical Encoders | 260 mA | 420 mA (Wi-Fi/USB burst) | 2,000 mA regulator rating (>4.7x margin) |
| **3.3 V Logic** | ESP32-S3 onboard LDO | TMC2209 VIO + 2x INA219 + Pull-ups | 35 mA | 60 mA | 500 mA LDO rating (>8x margin) |
| **Total 12 V Input** | 12 V 5 A PSU | Full Bench (Slew + LED + Logic) | **~1.0 A** | **~2.0 A (Stall)** | **5.0 A PSU (>2.5x peak headroom)** |

---

## 3. Grounding, Decoupling & EMI Hygiene

1. **Star Ground Topology:** High-current stepper return (`PGND` from TMC2209 `VMOT` ground) and LED MOSFET source return (`LED_GND`) terminate directly at the main 12 V distribution block star point—never daisy-chained through the ESP32-S3 breadboard ground rail.
2. **Bulk & Ceramic Decoupling:** Place a `100 µF / 25 V` low-ESR electrolytic capacitor + `100 nF` ceramic capacitor within 10 mm of each TMC2209 `VMOT` pin to suppress inductive kickback during microstep commutation.
3. **Encoder & I2C Signal Integrity:**
   - Route `ENC_X_A/B`, `ENC_Y_A/B`, and `I2C_SDA/SCL` using twisted-pair shielded 24 AWG cable kept at least 30 mm away from NEMA-17 phase wires (`A1/A2/B1/B2`).
   - Add 4.7 kΩ pull-up resistors to 3.3 V on `I2C_SDA` and `I2C_SCL` (400 kHz rise time < 300 ns).
4. **Connector Standardization:**
   - **Main 12 V Input:** Polarized XT60 with inline 5 A fast-blow fuse.
   - **Stepper Phases:** 4-pin JST-XH (keyed; prevents live hot-plugging damage to TMC2209).
   - **Encoders & Limit Switches:** 4-pin / 2-pin JST-PH (mechanically distinct from motor connectors to eliminate cross-plugging during field service).
5. **LED PWM Flicker Avoidance:** Run `LED_PWM_OUT` at **20 kHz** (above audible range and ≥ 40 cycles per 2 ms global-shutter exposure) so rolling/global shutter banding never aliases into optical luma measurements.
