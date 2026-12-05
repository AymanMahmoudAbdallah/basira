"""Pydantic schemas for Phase 2 Video Understanding (Modules E, F, G, H)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


VisibilityStateType = Literal[
    "TRACK_LOST",
    "OBJECT_NOT_DETECTED",
    "OBJECT_OCCLUDED",
    "OBJECT_VISIBLE",
    "OBJECT_DISAPPEARED",
    "OBJECT_REAPPEARED",
    "OBJECT_CARRIED",
    "UNKNOWN",
]

FinalObjectStateType = Literal[
    "ON_SURFACE",
    "BEING_HANDLED",
    "INTERACTED",
    "PICKED_UP",
    "CARRIED",
    "PLACED",
    "PLACED_DOWN",
    "OCCLUDED",
    "NOT_VISIBLE",
    "ABSENT",
    "UNKNOWN",
]

CandidateEventType = Literal[
    "FIRST_APPEARANCE",
    "MOVEMENT",
    "POSSIBLE_INTERACTION",
    "POSSIBLE_INTERACTION_LOSS",
    "POSSIBLE_PICKUP",
    "POSSIBLE_PLACEMENT",
    "POSSIBLE_CARRIED",
    "OCCLUSION",
    "DISAPPEARANCE",
    "POSSIBLE_DISAPPEARANCE",
    "REAPPEARANCE",
]


class TemporalEvent(BaseModel):
    """Structured temporal event extracted from tracking & event pipeline evidence."""

    event_id: str
    event_type: CandidateEventType
    timestamp_sec: float = Field(..., ge=0.0)
    track_id: Optional[int] = None
    object_uid: Optional[str] = None
    supporting_observations: List[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty: Literal["observed", "uncertain"] = "observed"
    related_frames: List[int] = Field(default_factory=list)
    event_status: Literal["observed", "candidate", "uncertain"] = "observed"
    uncertainty_reason: Optional[str] = None
    subject_uid: Optional[str] = None
    related_context_track_ids: List[int] = Field(default_factory=list)
    first_seen_sec: Optional[float] = None
    last_seen_sec: Optional[float] = None
    observed_timestamps_sec: List[float] = Field(default_factory=list)
    last_observed_sec: Optional[float] = None
    evaluation_time_sec: Optional[float] = None
    actual_disappearance_time_sec: Optional[float] = None
    possible_transition_start_sec: Optional[float] = None
    possible_transition_end_sec: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SelectedFrameMeta(BaseModel):
    """Metadata for a timestamped frame selected for VLM analysis."""

    frame_idx: int
    timestamp_sec: float
    width: int
    height: int
    reason: str
    segment_id: Optional[str] = None
    event_ids: List[str] = Field(default_factory=list)
    priority: float = 0.0
    selection_role: Optional[str] = None


class SelectedClipSegment(BaseModel):
    """Chronological video segment selected around temporal events."""

    segment_id: str
    start_sec: float
    end_sec: float
    trigger_event_ids: List[str] = Field(default_factory=list)
    is_fallback: bool = False
    priority_weight: float = 1.0
    anchor_timestamps_sec: List[float] = Field(default_factory=list)
    frames: List[SelectedFrameMeta] = Field(default_factory=list)


class FrameLevelObservation(BaseModel):
    """Structured visual observation grounded to one provided source frame."""

    raw_frame_idx: int
    timestamp_sec: float = Field(..., ge=0.0)
    visible_objects: List[str] = Field(default_factory=list)
    visual_observations: str = ""
    uncertainties: List[str] = Field(default_factory=list)


class CrossFrameObservation(BaseModel):
    """Cross-frame visual transition observed across provided selected frames."""

    observation_type: str = "state_change"
    first_seen_sec: float = Field(..., ge=0.0)
    last_seen_sec: float = Field(..., ge=0.0)
    observed_frame_indices: List[int] = Field(default_factory=list)
    observed_timestamps_sec: List[float] = Field(default_factory=list)
    description: str = ""
    uncertainty: Literal["observed", "strongly_supported", "possible", "unknown"] = "possible"


class ReconciledConflict(BaseModel):
    """Explicitly preserved disagreement or gap between tracking/events and VLM evidence."""

    conflict_type: str
    description: str
    event_ids: List[str] = Field(default_factory=list)
    object_uids: List[str] = Field(default_factory=list)
    timestamps_sec: List[float] = Field(default_factory=list)


class ReconciledClaimRecord(BaseModel):
    """Audit record for a single candidate claim evaluated during evidence reconciliation."""

    claim_id: str
    claim_type: str
    source_chunk: Optional[int] = None
    supporting_frame_indices: List[int] = Field(default_factory=list)
    supporting_timestamps_sec: List[float] = Field(default_factory=list)
    uncertainty: str = "possible"
    contradictory_claim_ids: List[str] = Field(default_factory=list)
    status: Literal["accepted", "rejected"] = "accepted"
    resolution_reason: str = ""


class ReconciliationReport(BaseModel):
    """Result of reconciling YOLO, tracking, relationships, Phase 3 events, and Qwen observations."""

    target_uid: Optional[str] = None
    context_uids: List[str] = Field(default_factory=list)
    supported_event_ids: List[str] = Field(default_factory=list)
    uncertain_event_ids: List[str] = Field(default_factory=list)
    conflicts: List[ReconciledConflict] = Field(default_factory=list)
    reconciled_summary_points: List[str] = Field(default_factory=list)
    rejected_vlm_claims: List[str] = Field(default_factory=list)
    tracking_vs_visibility_notes: List[str] = Field(default_factory=list)
    final_video_state: str = "UNKNOWN"
    final_state_reason: str = ""
    timeline_coverage_ratio: float = 0.0
    last_seen_sec: Optional[float] = None
    track_expired_sec: Optional[float] = None
    first_confirmed_absent_sec: Optional[float] = None
    claim_audit: List[ReconciledClaimRecord] = Field(default_factory=list)
    object_state_sequence: List[str] = Field(default_factory=list)
    omitted_endpoint_frames: List[int] = Field(default_factory=list)
    overall_certainty: Literal["observed", "partially_supported", "uncertain"] = "uncertain"


class VLMAnalysisResult(BaseModel):
    """Structured visual understanding output from Qwen2.5-VL (or MockVLMService)."""

    model_id: str
    is_mock_vlm: bool = False
    target_class: str
    initial_visible_state: str
    important_interactions: str
    movement_summary: str
    pickup_or_placement_assessment: str
    last_visible_state: str
    uncertain_periods: str
    raw_response: str = ""
    segment_timestamps: List[Dict[str, float]] = Field(default_factory=list)
    frame_observations: List[FrameLevelObservation] = Field(default_factory=list)
    cross_frame_observations: List[CrossFrameObservation] = Field(default_factory=list)
    global_cross_frame_observations: List[CrossFrameObservation] = Field(default_factory=list)
    is_valid_structured: bool = True
    validation_errors: List[str] = Field(default_factory=list)
    validation_failure_stages: List[str] = Field(default_factory=list)
    last_observed_state: Optional[str] = None
    final_video_state: str = "UNKNOWN"
    final_state_reason: str = ""
    visibility_state: VisibilityStateType = "UNKNOWN"
    timeline_coverage_ratio: float = 0.0
    is_complete_coverage: bool = False
    valid_chunk_count: int = 0
    total_chunk_count: int = 0


class EvidenceClaim(BaseModel):
    """Internal mapping linking a generated statement to timestamps and visual/tracking evidence."""

    statement: str
    timestamps_sec: List[float] = Field(default_factory=list)
    supporting_event_ids: List[str] = Field(default_factory=list)
    evidence_source: Literal["tracking+vlm", "tracking_only", "vlm_only"] = "tracking+vlm"
    is_uncertain: bool = False


class Phase2UnderstandingResult(BaseModel):
    """Complete Phase 2 Video Understanding output."""

    job_id: str
    target_class: str
    language: str = "en"
    final_description: str
    first_seen_sec: Optional[float] = None
    last_seen_sec: Optional[float] = None
    is_mock_inference: bool = False
    is_mock_vlm: bool = False
    vlm_model_id: str
    temporal_events: List[TemporalEvent] = Field(default_factory=list)
    selected_segments: List[SelectedClipSegment] = Field(default_factory=list)
    vlm_analysis: VLMAnalysisResult
    evidence_claims: List[EvidenceClaim] = Field(default_factory=list)
    reconciliation: Optional[ReconciliationReport] = None
    warnings: List[str] = Field(default_factory=list)
