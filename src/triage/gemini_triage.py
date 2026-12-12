from __future__ import annotations

import csv
import io
import json
import os
import time
from collections import deque
from typing import Any, Callable

import cv2
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.schemas.telemetry import CSV_COLUMN_ORDER, InspectionEventRecord, TelemetrySampleRow
from src.schemas.triage import FaultTriageReport, PersistedTriageRecord

SYSTEM_TRIAGE_PROMPT = """You are a KLA Field Service & Optical Metrology Triage Engineer.
Analyze the provided failed semiconductor/PCB optical inspection event using:
1. The captured optical frame (<=640px) and the aligned differential/anomaly overlay.
2. Deterministic metrology & electrical summary metrics (note: these are hard spec checks).
3. The synchronized 50 Hz electromechanical & PWM illumination telemetry CSV window.

Your job is to classify the PRIMARY physical root cause into one of:
- TRUE_SURFACE_DEFECT (motion, bus voltage, LED current, luma, and focus sharpness are nominal; defect is on the DUT itself)
- MECHANICAL_BACKLASH_SLIP (encoder lags commanded position >25 um during SETTLE/CAPTURE with normal motor current <900 mA and matching optical translation)
- MECHANICAL_STALL_JAM (motor current spikes >900 mA, 12V bus sags <11.5V, encoder freezes with huge error)
- ILLUMINATION_DRIFT_DROP (LED PWM command is nominal e.g. 80% while LED current drops <160 mA and mean_luma drops <55)
- OPTICAL_DEFOCUS_VIBRATION (elevated settling RMS vibration >15 um and collapsed laplacian_sharpness)
- COMPOUND_OR_UNKNOWN

Cite exact numbers from the CSV/metrology in `telemetry_evidence` and concrete visual features in `visual_evidence`."""


def _encode_resized_png(image_bgr: np.ndarray, max_dim: int = 512) -> bytes:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, max_dim / float(max(h, w)))
    if scale < 1.0:
        resized = cv2.resize(
            image_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = image_bgr
    ok, buf = cv2.imencode(".png", resized)
    if not ok:
        raise RuntimeError("Failed to encode PNG image for Gemini payload")
    return buf.tobytes()


def _format_telemetry_csv(rows: list[TelemetrySampleRow], max_rows: int = 20) -> str:
    if len(rows) > max_rows:
        # Keep stride across move + all CAPTURE rows
        cap_indices = {i for i, r in enumerate(rows) if r.trigger_active == 1 or r.phase == "CAPTURE"}
        step = max(1, len(rows) // (max_rows - len(cap_indices)))
        selected_idx = sorted(set(range(0, len(rows), step)) | cap_indices)
        sampled = [rows[i] for i in selected_idx]
    else:
        sampled = rows

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(CSV_COLUMN_ORDER))
    writer.writeheader()
    for row in sampled:
        writer.writerow(row.to_csv_dict())
    return buf.getvalue()


class GeminiFaultTriager:
    """Failure-gated multimodal root-cause triager backed by google-genai."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens_per_call: int = 10000,
        tpm_limit: int = 200_000,
        max_retries: int = 4,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        load_dotenv()
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
        self.max_tokens_per_call = max_tokens_per_call
        self.tpm_limit = tpm_limit
        self.max_retries = max_retries
        self._sleep = sleep_fn
        self._tpm_window: deque[tuple[float, int]] = deque()

        if client is not None:
            self.client = client
        else:
            resolved_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
            if not resolved_key:
                raise ValueError(
                    "GEMINI_API_KEY is not set. Add it to your local .env file before live triage."
                )
            self.client = genai.Client(api_key=resolved_key)

    def _enforce_tpm_budget(self, incoming_tokens: int) -> None:
        now = time.monotonic()
        while self._tpm_window and (now - self._tpm_window[0][0]) > 60.0:
            self._tpm_window.popleft()
        used = sum(tok for _, tok in self._tpm_window)
        if used + incoming_tokens > self.tpm_limit and self._tpm_window:
            wait_s = max(0.5, 60.0 - (now - self._tpm_window[0][0]) + 0.25)
            self._sleep(wait_s)
        self._tpm_window.append((time.monotonic(), incoming_tokens))

    def triage_if_failed(
        self,
        *,
        event: InspectionEventRecord,
        telemetry_rows: list[TelemetrySampleRow],
        captured_bgr: np.ndarray,
        overlay_bgr: np.ndarray,
    ) -> PersistedTriageRecord | None:
        """Return None immediately for passing dies (0 tokens); run Gemini only on failures."""
        if event.overall_pass:
            return None

        # Strip simulator ground truth so Gemini never sees synthetic labels
        safe_summary = event.model_dump(
            mode="json",
            exclude={
                "sim_ground_truth_fault",
                "gcs_image_uri",
                "gcs_overlay_uri",
                "gcs_telemetry_csv_uri",
            },
        )
        csv_window = _format_telemetry_csv(telemetry_rows)
        text_prompt = (
            f"{SYSTEM_TRIAGE_PROMPT}\n\n"
            f"### Deterministic Metrology & Vision Summary (JSON)\n"
            f"{json.dumps(safe_summary, indent=2)}\n\n"
            f"### Synchronized 50Hz Bench Telemetry Window (CSV)\n"
            f"{csv_window}"
        )

        cap_png = _encode_resized_png(captured_bgr, max_dim=640)
        ovl_png = _encode_resized_png(overlay_bgr, max_dim=640)
        contents = [
            text_prompt,
            types.Part.from_bytes(data=cap_png, mime_type="image/png"),
            types.Part.from_bytes(data=ovl_png, mime_type="image/png"),
        ]

        count_resp = self.client.models.count_tokens(model=self.model, contents=contents)
        prompt_tokens = int(getattr(count_resp, "total_tokens", 0) or 0)
        if prompt_tokens > self.max_tokens_per_call:
            raise ValueError(
                f"Prompt token count {prompt_tokens} exceeds per-call guard {self.max_tokens_per_call}"
            )
        self._enforce_tpm_budget(prompt_tokens)

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=FaultTriageReport,
            temperature=0.1,
        )

        last_err: Exception | None = None
        response: Any = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                msg = str(exc).lower()
                is_transient = any(k in msg for k in ("429", "resource_exhausted", "503", "500", "rate"))
                if not is_transient or attempt == self.max_retries - 1:
                    raise
                self._sleep(1.0 * (2**attempt))

        if response is None:
            raise RuntimeError(f"Gemini triage failed without response: {last_err}")

        parsed = getattr(response, "parsed", None)
        if parsed is None:
            parsed = FaultTriageReport.model_validate_json(response.text)
        elif not isinstance(parsed, FaultTriageReport):
            parsed = FaultTriageReport.model_validate(parsed)

        usage = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", prompt_tokens) or prompt_tokens)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

        return PersistedTriageRecord(
            **parsed.model_dump(),
            gemini_model=self.model,
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
        )


def offline_deterministic_triage(
    event: InspectionEventRecord,
) -> PersistedTriageRecord | None:
    """Offline rule-based fallback used ONLY for local dry-run demos when GEMINI_API_KEY is unset."""
    if event.overall_pass:
        return None

    if event.peak_motor_current_ma > 900.0 or event.min_bus_voltage_v < 11.5:
        cat = "MECHANICAL_STALL_JAM"
        sub = "MOTION_STAGE"
        sev = "CRITICAL"
        tool_induced = True
        telem = [
            f"peak_motor_current_ma={event.peak_motor_current_ma:.1f} mA (>900 mA limit)",
            f"min_bus_voltage_v={event.min_bus_voltage_v:.3f} V (<11.5 V limit)",
            f"pos_err_norm_um={event.pos_err_norm_um:.1f} um",
        ]
        vis = ["Large spatial registration offset caused by mid-move rail stall."]
        actions = [
            "Power down stepper rail and inspect linear guide/lead-screw for mechanical binding",
            "Verify TMC2209 current limit and 12V PSU harness voltage drop under load",
        ]
    elif event.mean_led_current_ma < 160.0 or event.mean_luma < 55.0:
        cat = "ILLUMINATION_DRIFT_DROP"
        sub = "ILLUMINATION_MODULE"
        sev = "HIGH"
        tool_induced = True
        telem = [
            f"mean_led_current_ma={event.mean_led_current_ma:.1f} mA at {event.led_pwm_cmd_pct:.1f}% PWM",
            f"mean_luma={event.mean_luma:.1f} (<55.0 minimum floor)",
        ]
        vis = ["Globally underexposed capture frame with reduced SNR across die features."]
        actions = [
            "Probe MOSFET gate PWM signal and ring-light series current on oscilloscope",
            "Inspect JST illumination connector for intermittent high resistance",
        ]
    elif event.settling_rms_um > 15.0:
        cat = "OPTICAL_DEFOCUS_VIBRATION"
        sub = "OPTICS_Z_MOUNT"
        sev = "MEDIUM"
        tool_induced = True
        telem = [
            f"settling_rms_um={event.settling_rms_um:.1f} um (>15 um settling spec)",
            f"laplacian_sharpness={event.laplacian_sharpness:.1f}",
        ]
        vis = ["Uniform edge softness and loss of fine trace/lead contrast."]
        actions = [
            "Check camera Z-mount lock collar and extend post-move settle dwell",
            "Re-run focus sharpness sweep across Z-axis positions",
        ]
    elif event.pos_err_norm_um > 25.0 and event.peak_motor_current_ma <= 900.0:
        cat = "MECHANICAL_BACKLASH_SLIP"
        sub = "MOTION_STAGE"
        sev = "HIGH"
        tool_induced = True
        telem = [
            f"pos_err_norm_um={event.pos_err_norm_um:.1f} um (>25 um spec) with nominal motor current {event.peak_motor_current_ma:.1f} mA",
            f"reg_dx_um={event.reg_dx_um:.1f} um, reg_dy_um={event.reg_dy_um:.1f} um",
        ]
        vis = ["Global rigid translation shift between golden template and captured die."]
        actions = [
            "Tighten NEMA-17 shaft coupler set screws and check belt/nut backlash",
            "Re-home stage and execute 20-cycle bidirectional repeatability test",
        ]
    else:
        cat = "TRUE_SURFACE_DEFECT"
        sub = "DUT_SURFACE"
        sev = "MEDIUM"
        tool_induced = False
        telem = [
            f"pos_err_norm_um={event.pos_err_norm_um:.1f} um (nominal <25 um)",
            f"mean_led_current_ma={event.mean_led_current_ma:.1f} mA, mean_luma={event.mean_luma:.1f}",
        ]
        vis = [f"Localized {event.top_defect_class} anomaly detected (score={event.max_score:.2f})."]
        actions = [
            "Flag die as defective in wafer map and archive inspection crop",
            "Review upstream process step if defect repeats at same die coordinate",
        ]

    return PersistedTriageRecord(
        event_id=event.event_id,
        root_cause_category=cat,
        severity=sev,
        confidence_score=0.88,
        is_tool_induced_false_defect=tool_induced,
        target_subsystem=sub,
        telemetry_evidence=telem,
        visual_evidence=vis,
        recommended_corrective_actions=actions,
        hardware_maintenance_required=tool_induced,
        gemini_model="offline_rule_fallback",
        prompt_tokens=0,
        completion_tokens=0,
    )
