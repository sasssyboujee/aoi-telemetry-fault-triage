from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

FaultCategory = Literal[
    "TRUE_SURFACE_DEFECT",
    "MECHANICAL_BACKLASH_SLIP",
    "MECHANICAL_STALL_JAM",
    "ILLUMINATION_DRIFT_DROP",
    "OPTICAL_DEFOCUS_VIBRATION",
    "COMPOUND_OR_UNKNOWN",
]


class FaultTriageReport(BaseModel):
    """Strict structured output schema enforced on `google-genai` multimodal calls."""

    event_id: str = Field(description="Unique inspection event identifier.")
    root_cause_category: FaultCategory = Field(
        description="Primary physical or surface root cause behind the failed inspection gate."
    )
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    confidence_score: float = Field(ge=0.0, le=1.0)
    is_tool_induced_false_defect: bool = Field(
        description=(
            "True when a hardware excursion (slip, stall, LED droop, defocus) caused or "
            "invalidated the optical failure rather than an actual die/substrate defect."
        )
    )
    target_subsystem: Literal[
        "MOTION_STAGE",
        "ILLUMINATION_MODULE",
        "OPTICS_Z_MOUNT",
        "DUT_SURFACE",
        "POWER_DISTRIBUTION",
    ]
    telemetry_evidence: list[str] = Field(
        description="2-4 exact quantitative citations from the 50Hz CSV window and deterministic metrology metrics."
    )
    visual_evidence: list[str] = Field(
        description="1-3 concrete visual observations from the captured frame and difference/anomaly overlay."
    )
    recommended_corrective_actions: list[str] = Field(
        description="Actionable field-service troubleshooting steps ordered by diagnostic priority."
    )
    hardware_maintenance_required: bool


class PersistedTriageRecord(FaultTriageReport):
    """BigQuery persistence wrapper adding token accounting & model metadata."""

    triage_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    gemini_model: str = Field(min_length=1)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)

    def to_bq_json(self) -> dict[str, object]:
        return self.model_dump(mode="json")

    def to_bq_json_dict(self) -> dict[str, object]:
        return self.to_bq_json()


StoredTriageRecord = PersistedTriageRecord
