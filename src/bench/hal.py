from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from src.schemas.telemetry import DatasetSource, TelemetrySampleRow


@dataclass(slots=True)
class DUTSample:
    """Device Under Test (DUT) image pair and metadata fed to the inspection bench."""

    sample_id: str
    dataset_source: DatasetSource
    template_path: Path
    defective_path: OptionalPath = None
    defect_label: str = "good"
    px_per_mm: float = 48.0
    metadata: dict[str, Any] = field(default_factory=dict)


OptionalPath = Path | None


@dataclass(slots=True)
class DieInspectionInput:
    """Input descriptor for inspecting a single die in a wafer scan."""

    run_id: str
    wafer_id: str
    die_id: str
    die_row: int
    die_col: int
    dataset_source: DatasetSource
    sample_id: str
    tested_image_path: Path
    template_image_path: OptionalPath = None
    px_per_mm: float | None = None


@dataclass(slots=True)
class BenchCaptureBundle:
    """Synchronized capture output returned by either the simulator or real ESP32 bench."""

    event_id: str
    run_id: str
    wafer_id: str
    die_id: str
    die_row: int
    die_col: int
    cmd_x_mm: float
    cmd_y_mm: float
    dataset_source: DatasetSource
    sample_id: str
    px_per_mm: float
    template_image: np.ndarray
    captured_image: np.ndarray
    telemetry_rows: list[TelemetrySampleRow]
    sim_ground_truth_fault: str | None = None

    @property
    def captured_bgr(self) -> np.ndarray:
        return self.captured_image

    @property
    def template_bgr(self) -> np.ndarray:
        return self.template_image


@runtime_checkable
class BenchControllerProtocol(Protocol):
    """Hardware Abstraction Layer shared by SimulatedBenchController and SerialHardwareController."""

    def home(self) -> None:
        """Home X/Y motion axes to mechanical limit switches."""
        ...

    def set_illumination_pwm(self, duty_pct: float) -> None:
        """Command 20 kHz MOSFET ring-light PWM duty cycle (0-100%)."""
        ...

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
        """Move stage to target die coordinates, record 50Hz telemetry, and capture frame."""
        ...

    def close(self) -> None:
        """Release serial port or simulation resources."""
        ...
