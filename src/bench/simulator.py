from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.bench.hal import BenchCaptureBundle, DUTSample, DieInspectionInput
from src.schemas.telemetry import TelemetryPhase, TelemetrySampleRow

DEFAULT_SPECS_PATH = Path(__file__).resolve().parents[2] / "configs" / "bench_specs.yaml"
DEFAULT_PROFILES_PATH = Path(__file__).resolve().parents[2] / "configs" / "fault_profiles.yaml"


def _quantize_um(value_mm: float, res_um: float) -> float:
    res_mm = res_um / 1000.0
    return round(value_mm / res_mm) * res_mm


class SimulatedBenchController:
    """Physics-realistic 2-axis stepper + quadrature encoder + INA219 + PWM LED simulator."""

    def __init__(
        self,
        specs_path: Path = DEFAULT_SPECS_PATH,
        profiles_path: Path = DEFAULT_PROFILES_PATH,
        seed: int = 42,
    ) -> None:
        self.specs: dict[str, Any] = yaml.safe_load(specs_path.read_text(encoding="utf-8"))
        self.profiles: dict[str, Any] = yaml.safe_load(
            profiles_path.read_text(encoding="utf-8")
        )["profiles"]
        self.rng = np.random.default_rng(seed)
        self._current_x_mm: float = 0.0
        self._current_y_mm: float = 0.0
        self._pwm_duty_pct: float = 80.0

    def home(self) -> None:
        self._current_x_mm = 0.0
        self._current_y_mm = 0.0

    def set_illumination_pwm(self, duty_pct: float) -> None:
        if not 0.0 <= duty_pct <= 100.0:
            raise ValueError(f"PWM duty cycle must be within [0, 100], got {duty_pct}")
        self._pwm_duty_pct = float(duty_pct)

    def close(self) -> None:
        return None

    def move_and_capture(
        self,
        die_or_none: DieInspectionInput | None = None,
        target_x_mm: float = 0.0,
        target_y_mm: float = 0.0,
        *,
        run_id: str | None = None,
        wafer_id: str | None = None,
        die_row: int | None = None,
        die_col: int | None = None,
        sample: DUTSample | None = None,
        fault_mode: str | None = None,
        fault_profile: str | None = None,
    ) -> BenchCaptureBundle:
        mode = fault_mode or fault_profile or "NOMINAL_PASS"
        if die_or_none is not None:
            px_default = (
                float(self.specs["optics"]["deeppcb_px_per_mm"])
                if die_or_none.dataset_source == "deeppcb"
                else float(self.specs["optics"]["mvtec_px_per_mm"])
            )
            tpl_p = die_or_none.template_image_path or die_or_none.tested_image_path
            sample = DUTSample(
                sample_id=die_or_none.sample_id,
                dataset_source=die_or_none.dataset_source,
                template_path=tpl_p,
                defective_path=die_or_none.tested_image_path,
                px_per_mm=die_or_none.px_per_mm or px_default,
            )
            run_id = die_or_none.run_id
            wafer_id = die_or_none.wafer_id
            die_row = die_or_none.die_row
            die_col = die_or_none.die_col
        assert sample is not None and run_id is not None and wafer_id is not None
        assert die_row is not None and die_col is not None
        fault_mode = mode
        if fault_mode not in self.profiles:
            raise ValueError(f"Unknown fault_mode '{fault_mode}'")

        profile = self.profiles[fault_mode]
        die_id = f"{wafer_id}_R{die_row:02d}_C{die_col:02d}"
        event_id = f"{run_id}_{die_id}_{uuid.uuid4().hex[:8]}"

        template_img = cv2.imread(str(sample.template_path), cv2.IMREAD_COLOR)
        if template_img is None:
            raise FileNotFoundError(f"Could not read template image: {sample.template_path}")

        if profile["use_defective_image"] and sample.defective_path is not None:
            base_img = cv2.imread(str(sample.defective_path), cv2.IMREAD_COLOR)
            if base_img is None:
                raise FileNotFoundError(f"Could not read defective image: {sample.defective_path}")
        else:
            base_img = template_img.copy()

        telemetry_rows = self._simulate_motion_telemetry(
            run_id=run_id,
            die_id=die_id,
            start_x_mm=self._current_x_mm,
            start_y_mm=self._current_y_mm,
            target_x_mm=target_x_mm,
            target_y_mm=target_y_mm,
            profile=profile,
            fault_mode=fault_mode,
        )

        capture_rows = [r for r in telemetry_rows if r.trigger_active == 1]
        mean_err_x_um = float(np.mean([r.pos_err_x_um for r in capture_rows]))
        mean_err_y_um = float(np.mean([r.pos_err_y_um for r in capture_rows]))

        captured_img = self._apply_optical_physics(
            image=base_img,
            err_x_um=mean_err_x_um,
            err_y_um=mean_err_y_um,
            px_per_mm=sample.px_per_mm,
            profile=profile,
        )

        self._current_x_mm = float(target_x_mm)
        self._current_y_mm = float(target_y_mm)

        return BenchCaptureBundle(
            event_id=event_id,
            run_id=run_id,
            wafer_id=wafer_id,
            die_id=die_id,
            die_row=die_row,
            die_col=die_col,
            cmd_x_mm=float(target_x_mm),
            cmd_y_mm=float(target_y_mm),
            dataset_source=sample.dataset_source,
            sample_id=sample.sample_id,
            px_per_mm=sample.px_per_mm,
            template_image=template_img,
            captured_image=captured_img,
            telemetry_rows=telemetry_rows,
            sim_ground_truth_fault=fault_mode,
        )

    def _simulate_motion_telemetry(
        self,
        *,
        run_id: str,
        die_id: str,
        start_x_mm: float,
        start_y_mm: float,
        target_x_mm: float,
        target_y_mm: float,
        profile: dict[str, Any],
        fault_mode: str,
    ) -> list[TelemetrySampleRow]:
        dt_ms = 1000.0 / float(self.specs["motion"]["sample_rate_hz"])
        enc_res_um = float(self.specs["motion"]["encoder_resolution_um"])
        v_nom = float(self.specs["electrical"]["nominal_bus_voltage_v"])
        r_harness = float(self.specs["electrical"]["harness_resistance_ohm"])

        # 50 samples -> 1000 ms move window across 5 trapezoidal/capture phases
        phase_plan: list[tuple[TelemetryPhase, int]] = [
            ("ACCEL", 8),
            ("CRUISE", 16),
            ("DECEL", 8),
            ("SETTLE", 12),
            ("CAPTURE", 6),
        ]
        total_move_steps = 32  # ACCEL + CRUISE + DECEL

        # Ensure noticeable delta even if start == target on first die
        dx = target_x_mm - start_x_mm
        dy = target_y_mm - start_y_mm
        if math.hypot(dx, dy) < 1e-6:
            dx = 5.0
            start_x_mm = target_x_mm - dx

        lag_lo, lag_hi = profile["backlash_lag_um_range"]
        target_lag_um = float(self.rng.uniform(lag_lo, lag_hi))
        lag_sign_x = 1.0 if dx >= 0 else -1.0
        lag_sign_y = 0.25 if abs(dy) > 0.1 else 0.0

        peak_i_lo, peak_i_hi = profile["peak_motor_current_ma_range"]
        hold_i_lo, hold_i_hi = profile["hold_motor_current_ma_range"]
        led_i_lo, led_i_hi = profile["led_current_ma_range"]
        peak_i_target = float(self.rng.uniform(peak_i_lo, peak_i_hi))
        hold_i_target = float(self.rng.uniform(hold_i_lo, hold_i_hi))
        led_i_base = float(self.rng.uniform(led_i_lo, led_i_hi))
        pwm_cmd = float(self._pwm_duty_pct if fault_mode != "ILLUMINATION_DRIFT_DROP" else profile["led_pwm_cmd_pct"])

        stall_active = fault_mode == "MECHANICAL_STALL_JAM"
        stall_step = 13  # Bind mid-cruise
        frozen_enc_x: float | None = None
        frozen_enc_y: float | None = None

        rows: list[TelemetrySampleRow] = []
        step_idx = 0
        for phase, count in phase_plan:
            for local_i in range(count):
                t_ms = round(step_idx * dt_ms, 2)
                if step_idx < total_move_steps:
                    # Smooth S-curve progress along trapezoidal move
                    u = (step_idx + 1) / total_move_steps
                    s = 0.5 * (1.0 - math.cos(math.pi * u))
                else:
                    s = 1.0

                cmd_x = start_x_mm + dx * s
                cmd_y = start_y_mm + dy * s

                # Base tracking lag + mechanical effects
                if stall_active and step_idx >= stall_step:
                    if frozen_enc_x is None:
                        frozen_enc_x = cmd_x - (target_lag_um / 1000.0) * 0.15
                        frozen_enc_y = cmd_y
                    enc_x_raw = frozen_enc_x + float(self.rng.normal(0.0, 0.0003))
                    enc_y_raw = frozen_enc_y + float(self.rng.normal(0.0, 0.0003))
                elif phase in ("ACCEL", "CRUISE", "DECEL"):
                    dynamic_lag_mm = (target_lag_um / 1000.0) * min(1.0, 0.35 + 0.65 * s)
                    enc_x_raw = cmd_x - lag_sign_x * dynamic_lag_mm + float(self.rng.normal(0.0, 0.001))
                    enc_y_raw = cmd_y - lag_sign_y * dynamic_lag_mm + float(self.rng.normal(0.0, 0.001))
                elif phase == "SETTLE":
                    decay = math.exp(-local_i / 4.0)
                    ring_amp_mm = (float(profile["settling_ringing_um"]) * 1.414) / 1000.0
                    ring_x = ring_amp_mm * math.sin(local_i * 1.35) * (
                        1.0 if fault_mode == "OPTICAL_DEFOCUS_VIBRATION" else decay
                    )
                    ring_y = ring_amp_mm * 0.65 * math.cos(local_i * 1.35) * (
                        1.0 if fault_mode == "OPTICAL_DEFOCUS_VIBRATION" else decay
                    )
                    static_lag_mm = (target_lag_um / 1000.0) if fault_mode == "MECHANICAL_BACKLASH_SLIP" else (target_lag_um / 1000.0) * decay * 0.5
                    enc_x_raw = cmd_x - lag_sign_x * static_lag_mm + ring_x + float(self.rng.normal(0.0, 0.0005))
                    enc_y_raw = cmd_y - lag_sign_y * static_lag_mm + ring_y + float(self.rng.normal(0.0, 0.0005))
                else:  # CAPTURE
                    if fault_mode == "MECHANICAL_BACKLASH_SLIP":
                        static_lag_mm = target_lag_um / 1000.0
                        vib_x = float(self.rng.normal(0.0, 0.0008))
                        vib_y = float(self.rng.normal(0.0, 0.0008))
                    elif fault_mode == "OPTICAL_DEFOCUS_VIBRATION":
                        static_lag_mm = 0.0
                        ring_amp_mm = (float(profile["settling_ringing_um"]) * 1.35) / 1000.0
                        vib_x = ring_amp_mm * math.sin((local_i + 12) * 1.45)
                        vib_y = ring_amp_mm * 0.7 * math.cos((local_i + 12) * 1.45)
                    else:
                        static_lag_mm = (target_lag_um / 1000.0) * 0.35
                        vib_x = float(self.rng.normal(0.0, 0.0006))
                        vib_y = float(self.rng.normal(0.0, 0.0006))
                    enc_x_raw = cmd_x - lag_sign_x * static_lag_mm + vib_x
                    enc_y_raw = cmd_y - lag_sign_y * static_lag_mm + vib_y

                enc_x = _quantize_um(enc_x_raw, enc_res_um)
                enc_y = _quantize_um(enc_y_raw, enc_res_um)
                err_x_um = (enc_x - cmd_x) * 1000.0
                err_y_um = (enc_y - cmd_y) * 1000.0

                # Electrical current profile
                if stall_active and step_idx >= stall_step:
                    if step_idx < stall_step + 10:
                        motor_i = peak_i_target + float(self.rng.normal(0.0, 18.0))
                    else:
                        motor_i = hold_i_target + float(self.rng.normal(0.0, 15.0))
                elif phase == "ACCEL":
                    motor_i = peak_i_target * (0.82 + 0.18 * math.sin((local_i + 1) / count * math.pi)) + float(
                        self.rng.normal(0.0, 8.0)
                    )
                elif phase == "CRUISE":
                    motor_i = 0.74 * peak_i_target + float(self.rng.normal(0.0, 10.0))
                elif phase == "DECEL":
                    motor_i = 0.68 * peak_i_target + float(self.rng.normal(0.0, 10.0))
                else:
                    motor_i = hold_i_target + float(self.rng.normal(0.0, 4.0))

                motor_i = max(50.0, motor_i)
                led_i = max(5.0, led_i_base + float(self.rng.normal(0.0, 1.5)))
                bus_v = v_nom - ((motor_i + led_i) / 1000.0) * r_harness + float(self.rng.normal(0.0, 0.008))
                trigger_active = 1 if (phase == "CAPTURE" and 1 <= local_i <= 4) else 0

                rows.append(
                    TelemetrySampleRow(
                        timestamp_ms=t_ms,
                        run_id=run_id,
                        die_id=die_id,
                        phase=phase,
                        cmd_x_mm=round(cmd_x, 5),
                        cmd_y_mm=round(cmd_y, 5),
                        enc_x_mm=round(enc_x, 5),
                        enc_y_mm=round(enc_y, 5),
                        pos_err_x_um=round(err_x_um, 2),
                        pos_err_y_um=round(err_y_um, 2),
                        bus_voltage_v=round(bus_v, 3),
                        motor_current_ma=round(motor_i, 2),
                        led_pwm_cmd_pct=round(pwm_cmd, 1),
                        led_current_ma=round(led_i, 2),
                        trigger_active=trigger_active,
                    )
                )
                step_idx += 1

        return rows

    def _apply_optical_physics(
        self,
        *,
        image: np.ndarray,
        err_x_um: float,
        err_y_um: float,
        px_per_mm: float,
        profile: dict[str, Any],
    ) -> np.ndarray:
        out = image.copy()

        # 1. Translate image proportionally to encoder stage error
        shift_x_px = (err_x_um / 1000.0) * px_per_mm
        shift_y_px = (err_y_um / 1000.0) * px_per_mm
        if abs(shift_x_px) > 0.05 or abs(shift_y_px) > 0.05:
            h, w = out.shape[:2]
            mat = np.float32([[1.0, 0.0, shift_x_px], [0.0, 1.0, shift_y_px]])
            out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        # 2. Optical defocus / Z-mount vibration blur
        ksize = int(profile.get("blur_kernel_size", 0))
        if ksize >= 3:
            if ksize % 2 == 0:
                ksize += 1
            out = cv2.GaussianBlur(out, (ksize, ksize), sigmaX=3.2)

        # 3. Illumination scale + camera shot/read noise
        luma_lo, luma_hi = profile["luma_scale_range"]
        luma_scale = float(self.rng.uniform(luma_lo, luma_hi))
        noise_sigma = 2.8 if luma_scale < 0.5 else 1.5
        noisy = out.astype(np.float32) * luma_scale + self.rng.normal(0.0, noise_sigma, size=out.shape).astype(np.float32)
        return np.clip(noisy, 0.0, 255.0).astype(np.uint8)


def render_oscilloscope_plot(
    telemetry_rows: list[TelemetrySampleRow],
    output_path: Path,
    title: str | None = None,
) -> Path:
    """Render a 4-channel virtual oscilloscope PNG of a single die capture move."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    t = [r.timestamp_ms for r in telemetry_rows]
    err_norm = [math.hypot(r.pos_err_x_um, r.pos_err_y_um) for r in telemetry_rows]
    motor_i = [r.motor_current_ma for r in telemetry_rows]
    led_i = [r.led_current_ma for r in telemetry_rows]
    bus_v = [r.bus_voltage_v for r in telemetry_rows]
    trig = [r.trigger_active for r in telemetry_rows]

    fig, axes = plt.subplots(4, 1, figsize=(9, 7.5), sharex=True)
    fig.suptitle(title or f"Bench Virtual Oscilloscope — {telemetry_rows[0].die_id}", fontsize=12, fontweight="bold")

    axes[0].plot(t, err_norm, color="#1f77b4", linewidth=1.6, label="|Pos Error| (um)")
    axes[0].axhline(25.0, color="#d62728", linestyle="--", linewidth=1.0, label="25 um Spec")
    axes[0].set_ylabel("Pos Err (um)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, motor_i, color="#ff7f0e", linewidth=1.6, label="Motor Current (mA)")
    axes[1].plot(t, led_i, color="#2ca02c", linewidth=1.4, label="LED Current (mA)")
    axes[1].axhline(900.0, color="#d62728", linestyle="--", linewidth=1.0, label="900 mA Max")
    axes[1].set_ylabel("Current (mA)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, bus_v, color="#9467bd", linewidth=1.6, label="12V Bus (V)")
    axes[2].axhline(11.5, color="#d62728", linestyle="--", linewidth=1.0, label="11.5 V Min")
    axes[2].set_ylabel("Bus (V)")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.3)

    axes[3].step(t, trig, where="mid", color="#17becf", linewidth=1.8, label="Camera Trigger")
    axes[3].set_ylabel("Trigger")
    axes[3].set_xlabel("Time (ms)")
    axes[3].set_ylim(-0.1, 1.3)
    axes[3].legend(loc="upper right", fontsize=8)
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


PhysicsBenchSimulator = SimulatedBenchController
