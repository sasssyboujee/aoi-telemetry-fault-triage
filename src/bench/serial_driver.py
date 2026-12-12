from __future__ import annotations

import json
import uuid
from pathlib import Path

import cv2
import serial

from src.bench.hal import BenchCaptureBundle, DUTSample
from src.schemas.telemetry import TelemetrySampleRow


class SerialHardwareController:
    """Hardware-ready pyserial controller matching docs/01_block_diagram_and_io_map.md.

    Speaks newline-delimited JSON commands to an ESP32 + TMC2209 + INA219 + quadrature
    encoder bench firmware, plus an OpenCV USB microscope camera index.
    """

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baudrate: int = 115200,
        camera_index: int = 0,
        timeout_s: float = 5.0,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout_s = timeout_s
        self._serial = serial.Serial(port=port, baudrate=baudrate, timeout=timeout_s)
        self._cap = cv2.VideoCapture(camera_index)

    def _send_cmd(self, payload: dict) -> dict:
        line = json.dumps(payload) + "\n"
        self._serial.write(line.encode("utf-8"))
        raw = self._serial.readline().decode("utf-8").strip()
        if not raw:
            raise TimeoutError(f"No response from bench controller on {self.port}")
        return json.loads(raw)

    def home(self) -> None:
        resp = self._send_cmd({"cmd": "HOME"})
        if resp.get("status") != "OK":
            raise RuntimeError(f"Homing failed: {resp}")

    def set_illumination_pwm(self, duty_pct: float) -> None:
        resp = self._send_cmd({"cmd": "SET_LED_PWM", "duty_pct": float(duty_pct)})
        if resp.get("status") != "OK":
            raise RuntimeError(f"LED PWM command failed: {resp}")

    def move_and_capture(
        self,
        *,
        run_id: str,
        wafer_id: str,
        die_row: int,
        die_col: int,
        target_x_mm: float,
        target_y_mm: float,
        sample: DUTSample,
        fault_mode: str = "NOMINAL_PASS",
    ) -> BenchCaptureBundle:
        die_id = f"{wafer_id}_R{die_row:02d}_C{die_col:02d}"
        event_id = f"{run_id}_{die_id}_{uuid.uuid4().hex[:8]}"

        resp = self._send_cmd(
            {
                "cmd": "MOVE_AND_SAMPLE",
                "run_id": run_id,
                "die_id": die_id,
                "x_mm": float(target_x_mm),
                "y_mm": float(target_y_mm),
            }
        )
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to grab frame from USB inspection camera.")

        template_img = cv2.imread(str(sample.template_path), cv2.IMREAD_COLOR)
        if template_img is None:
            raise FileNotFoundError(f"Missing template image: {sample.template_path}")

        rows = [TelemetrySampleRow.model_validate(item) for item in resp.get("telemetry", [])]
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
            captured_image=frame,
            telemetry_rows=rows,
            sim_ground_truth_fault=None,
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
        if self._serial is not None and self._serial.is_open:
            self._serial.close()
