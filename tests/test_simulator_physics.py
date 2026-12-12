import math
from pathlib import Path

import cv2
import numpy as np

from src.bench.hal import BenchControllerProtocol, DUTSample
from src.bench.simulator import SimulatedBenchController, render_oscilloscope_plot


def _make_synthetic_sample(tmp_path: Path) -> DUTSample:
    img = np.full((256, 256, 3), 180, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (216, 216), (40, 120, 40), 3)
    cv2.circle(img, (128, 128), 36, (30, 30, 30), -1)
    for x in range(48, 220, 24):
        cv2.line(img, (x, 20), (x, 236), (90, 90, 90), 2)

    t_path = tmp_path / "temp.png"
    d_path = tmp_path / "test.png"
    cv2.imwrite(str(t_path), img)
    defective = img.copy()
    cv2.circle(defective, (160, 90), 10, (0, 0, 255), -1)
    cv2.imwrite(str(d_path), defective)

    return DUTSample(
        sample_id="SYNTH_001",
        dataset_source="deeppcb",
        template_path=t_path,
        defective_path=d_path,
        defect_label="open",
        px_per_mm=48.0,
    )


def test_simulator_satisfies_hal_protocol_and_all_fault_invariants(tmp_path: Path) -> None:
    bench = SimulatedBenchController(seed=123)
    assert isinstance(bench, BenchControllerProtocol)
    bench.home()
    sample = _make_synthetic_sample(tmp_path)

    # 1. NOMINAL_PASS
    nom = bench.move_and_capture(
        run_id="TEST", wafer_id="W01", die_row=0, die_col=0,
        target_x_mm=10.0, target_y_mm=10.0, sample=sample, fault_mode="NOMINAL_PASS"
    )
    cap_rows = [r for r in nom.telemetry_rows if r.trigger_active == 1]
    assert len(nom.telemetry_rows) == 50
    assert len(cap_rows) == 4
    assert max(r.motor_current_ma for r in nom.telemetry_rows) < 900.0
    assert min(r.bus_voltage_v for r in nom.telemetry_rows) >= 11.5
    assert max(math.hypot(r.pos_err_x_um, r.pos_err_y_um) for r in cap_rows) < 25.0

    # 2. MECHANICAL_BACKLASH_SLIP: normal current + >80 um encoder lag
    slip = bench.move_and_capture(
        run_id="TEST", wafer_id="W01", die_row=0, die_col=1,
        target_x_mm=20.0, target_y_mm=10.0, sample=sample, fault_mode="MECHANICAL_BACKLASH_SLIP"
    )
    slip_cap = [r for r in slip.telemetry_rows if r.trigger_active == 1]
    assert max(r.motor_current_ma for r in slip.telemetry_rows) < 850.0
    assert float(np.mean([math.hypot(r.pos_err_x_um, r.pos_err_y_um) for r in slip_cap])) > 80.0

    # 3. MECHANICAL_STALL_JAM: >1100 mA spike, <11.5V bus sag, >500 um error
    stall = bench.move_and_capture(
        run_id="TEST", wafer_id="W01", die_row=0, die_col=2,
        target_x_mm=30.0, target_y_mm=10.0, sample=sample, fault_mode="MECHANICAL_STALL_JAM"
    )
    stall_cap = [r for r in stall.telemetry_rows if r.trigger_active == 1]
    assert max(r.motor_current_ma for r in stall.telemetry_rows) > 1100.0
    assert min(r.bus_voltage_v for r in stall.telemetry_rows) < 11.5
    assert float(np.mean([math.hypot(r.pos_err_x_um, r.pos_err_y_um) for r in stall_cap])) > 500.0

    # 4. ILLUMINATION_DRIFT_DROP: LED current < 100 mA + dark image
    dark = bench.move_and_capture(
        run_id="TEST", wafer_id="W01", die_row=0, die_col=3,
        target_x_mm=40.0, target_y_mm=10.0, sample=sample, fault_mode="ILLUMINATION_DRIFT_DROP"
    )
    assert float(np.mean([r.led_current_ma for r in dark.telemetry_rows])) < 100.0
    assert float(np.mean(dark.captured_image)) < 0.45 * float(np.mean(dark.template_image))

    # 5. OPTICAL_DEFOCUS_VIBRATION: elevated settling RMS + blurred image sharpness
    blur = bench.move_and_capture(
        run_id="TEST", wafer_id="W01", die_row=0, die_col=4,
        target_x_mm=50.0, target_y_mm=10.0, sample=sample, fault_mode="OPTICAL_DEFOCUS_VIBRATION"
    )
    settle_rows = [r for r in blur.telemetry_rows if r.phase == "SETTLE"]
    rms_um = math.sqrt(float(np.mean([r.pos_err_x_um**2 + r.pos_err_y_um**2 for r in settle_rows])))
    assert rms_um > 20.0
    sharp_nom = cv2.Laplacian(cv2.cvtColor(nom.captured_image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    sharp_blur = cv2.Laplacian(cv2.cvtColor(blur.captured_image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    assert sharp_blur < 0.35 * sharp_nom

    # 6. Scope plot export
    scope_out = Path("outputs/validation_plots/test_stall_scope.png")
    render_oscilloscope_plot(stall.telemetry_rows, scope_out)
    assert scope_out.exists() and scope_out.stat().st_size > 1000
