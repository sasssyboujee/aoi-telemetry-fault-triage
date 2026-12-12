from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.metrology.alignment import AlignmentResult
from src.metrology.image_quality import ImageQualityMetrics
from src.schemas.telemetry import TelemetrySampleRow

DEFAULT_SPECS_PATH = Path(__file__).resolve().parents[2] / "configs" / "bench_specs.yaml"


@dataclass(slots=True)
class ElectricalMotionSummary:
    cmd_x_mm: float
    cmd_y_mm: float
    enc_x_mm: float
    enc_y_mm: float
    pos_err_norm_um: float
    settling_rms_um: float
    peak_motor_current_ma: float
    mean_hold_current_ma: float
    min_bus_voltage_v: float
    led_pwm_cmd_pct: float
    mean_led_current_ma: float
    electrical_motion_gate_pass: bool
    gate_failures: list[str]


@dataclass(slots=True)
class OpticalGateSummary:
    optical_gate_pass: bool
    gate_failures: list[str]


def load_bench_specs(specs_path: Path = DEFAULT_SPECS_PATH) -> dict[str, Any]:
    return yaml.safe_load(specs_path.read_text(encoding="utf-8"))


def evaluate_electrical_motion_gates(
    telemetry_rows: list[TelemetrySampleRow],
    specs: dict[str, Any] | None = None,
) -> ElectricalMotionSummary:
    """Verify deterministic encoder positioning, settling RMS, current, and 12V rail limits."""
    if not telemetry_rows:
        raise ValueError("telemetry_rows cannot be empty")
    cfg = specs or load_bench_specs()

    cap_rows = [r for r in telemetry_rows if r.trigger_active == 1] or telemetry_rows[-4:]
    settle_rows = [r for r in telemetry_rows if r.phase in ("SETTLE", "CAPTURE")] or cap_rows
    hold_rows = [r for r in telemetry_rows if r.phase in ("SETTLE", "CAPTURE")] or telemetry_rows[-6:]

    cmd_x = float(cap_rows[-1].cmd_x_mm)
    cmd_y = float(cap_rows[-1].cmd_y_mm)
    enc_x = float(np.mean([r.enc_x_mm for r in cap_rows]))
    enc_y = float(np.mean([r.enc_y_mm for r in cap_rows]))

    pos_err_norm_um = float(
        np.mean([math.hypot(r.pos_err_x_um, r.pos_err_y_um) for r in cap_rows])
    )
    settling_rms_um = math.sqrt(
        float(np.mean([r.pos_err_x_um**2 + r.pos_err_y_um**2 for r in settle_rows]))
    )
    peak_motor_i = max(r.motor_current_ma for r in telemetry_rows)
    mean_hold_i = float(np.mean([r.motor_current_ma for r in hold_rows]))
    min_bus_v = min(r.bus_voltage_v for r in telemetry_rows)
    pwm_cmd = float(cap_rows[-1].led_pwm_cmd_pct)
    mean_led_i = float(np.mean([r.led_current_ma for r in cap_rows]))

    failures: list[str] = []
    if pos_err_norm_um > float(cfg["motion"]["max_pos_err_um"]):
        failures.append(f"pos_err_norm_um={pos_err_norm_um:.1f}>{cfg['motion']['max_pos_err_um']}")
    if settling_rms_um > float(cfg["motion"]["max_settling_rms_um"]):
        failures.append(f"settling_rms_um={settling_rms_um:.1f}>{cfg['motion']['max_settling_rms_um']}")
    if peak_motor_i > float(cfg["electrical"]["max_motor_current_ma"]):
        failures.append(f"peak_motor_current_ma={peak_motor_i:.1f}>{cfg['electrical']['max_motor_current_ma']}")
    if min_bus_v < float(cfg["electrical"]["min_bus_voltage_v"]):
        failures.append(f"min_bus_voltage_v={min_bus_v:.3f}<{cfg['electrical']['min_bus_voltage_v']}")
    if mean_led_i < float(cfg["electrical"]["min_led_current_ma"]):
        failures.append(f"mean_led_current_ma={mean_led_i:.1f}<{cfg['electrical']['min_led_current_ma']}")

    return ElectricalMotionSummary(
        cmd_x_mm=round(cmd_x, 5),
        cmd_y_mm=round(cmd_y, 5),
        enc_x_mm=round(enc_x, 5),
        enc_y_mm=round(enc_y, 5),
        pos_err_norm_um=round(pos_err_norm_um, 2),
        settling_rms_um=round(settling_rms_um, 2),
        peak_motor_current_ma=round(peak_motor_i, 2),
        mean_hold_current_ma=round(mean_hold_i, 2),
        min_bus_voltage_v=round(min_bus_v, 3),
        led_pwm_cmd_pct=round(pwm_cmd, 1),
        mean_led_current_ma=round(mean_led_i, 2),
        electrical_motion_gate_pass=len(failures) == 0,
        gate_failures=failures,
    )


def evaluate_optical_gates(
    alignment: AlignmentResult,
    quality: ImageQualityMetrics,
    specs: dict[str, Any] | None = None,
    dataset_source: str | None = None,
) -> OpticalGateSummary:
    """Verify deterministic optical registration, illumination luma, and focus sharpness."""
    cfg = specs or load_bench_specs()
    opt_cfg = cfg["optical"]

    sharpness_floor = float(opt_cfg["min_laplacian_sharpness"])
    if dataset_source and dataset_source in opt_cfg.get("sharpness_floor_by_source", {}):
        sharpness_floor = float(opt_cfg["sharpness_floor_by_source"][dataset_source])

    failures: list[str] = []
    reg_norm_um = math.hypot(alignment.reg_dx_um, alignment.reg_dy_um)
    if reg_norm_um > float(opt_cfg["max_reg_offset_um"]):
        failures.append(f"reg_offset_um={reg_norm_um:.1f}>{opt_cfg['max_reg_offset_um']}")
    if alignment.ncc_alignment_score < float(opt_cfg["min_ncc_alignment"]):
        failures.append(f"ncc_alignment_score={alignment.ncc_alignment_score:.3f}<{opt_cfg['min_ncc_alignment']}")
    if quality.mean_luma < float(opt_cfg["min_mean_luma"]):
        failures.append(f"mean_luma={quality.mean_luma:.1f}<{opt_cfg['min_mean_luma']}")
    if quality.laplacian_sharpness < sharpness_floor:
        failures.append(
            f"laplacian_sharpness={quality.laplacian_sharpness:.1f}<{sharpness_floor}"
        )

    return OpticalGateSummary(
        optical_gate_pass=len(failures) == 0,
        gate_failures=failures,
    )
