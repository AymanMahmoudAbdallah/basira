"""Pydantic schemas for Phase 1 detection, tracking, and structured MVP results."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.schemas.video import VideoMetadata


class DetectionItem(BaseModel):
    """Single object detection on a sampled frame."""

    class_id: int
    class_name: str
    confidence: float
    bbox: List[float] = Field(..., description="[x1, y1, x2, y2] in pixels")
    bbox_norm: List[float] = Field(..., description="[x1, y1, x2, y2] normalized [0, 1]")
    timestamp_sec: float
    sampled_frame_idx: int
    raw_frame_idx: int


class TrackedDetectionItem(DetectionItem):
    """Tracked detection enriched with job-scoped Track ID and lifecycle state."""

    track_id: Optional[int] = None
    object_uid: Optional[str] = None
    center: List[int] = Field(default_factory=list)
    center_norm: List[float] = Field(default_factory=list)
    tracking_status: str = "tracked"
    lifecycle_state: str = "active"
    track_age_frames: int = 0


class TrackTrajectory(BaseModel):
    """Aggregated trajectory for one physical object instance within a video job."""

    track_id: int
    object_uid: str
    class_id: int
    class_name: str
    first_seen_sec: float
    last_seen_sec: float
    observation_count: int
    peak_confidence: float
    recovery_count: int = 0
    final_status: str = "active"
    bbox_history: List[List[float]] = Field(default_factory=list)
    bbox_norm_history: List[List[float]] = Field(default_factory=list)
    timestamps_sec: List[float] = Field(default_factory=list)
    confidences: List[float] = Field(default_factory=list)


class SpatialRelationshipObservation(BaseModel):
    """Deterministic geometric relationship observed between two tracked objects on one frame."""

    sampled_frame_idx: int
    raw_frame_idx: int
    timestamp_sec: float
    subject_uid: str
    subject_track_id: int
    subject_class_name: str
    subject_role: str = Field(..., description="'target' or 'context'")
    relation_type: str
    object_uid: str
    object_track_id: int
    object_class_name: str
    object_role: str = Field(..., description="'target' or 'context'")
    iou: float = 0.0
    edge_distance_norm: float = 0.0
    center_distance_norm: float = 0.0


class TemporalRelationshipSummary(BaseModel):
    """Temporal observation span and state evolution of a geometric relationship across frames."""

    relationship_id: str
    subject_uid: str
    subject_track_id: int
    subject_class_name: str
    subject_role: str
    object_uid: str
    object_track_id: int
    object_class_name: str
    object_role: str
    relation_type: str
    first_seen_sec: float
    last_seen_sec: float
    duration_sec: float = Field(..., description="Elapsed span (last_seen_sec - first_seen_sec), not proven continuous persistence.")
    elapsed_span_sec: float = 0.0
    observation_count: int
    persists_across_frames: bool = Field(False, description="Legacy alias for observation_count >= 2.")
    observed_in_multiple_frames: bool = False
    observed_on_all_sampled_frames: bool = Field(
        False,
        description="True if observed on every processed sampled frame in [first_seen_sec, last_seen_sec]; does not prove continuous real-time persistence between sampled frames.",
    )
    continuous_persistence_proven: bool = Field(
        False,
        description="Always False for sparse sampled frames since intervals between samples are unobserved.",
    )
    observed_timestamps_sec: List[float] = Field(default_factory=list)
    pair_state_history: List[str] = Field(default_factory=list)


class Phase1TrackingResult(BaseModel):
    """Structured output of the Phase 1 Functional MVP pipeline."""

    job_id: str
    target_class: str
    target_class_id: int
    detector_backend: str = Field(..., description="'yolo11' or 'mock_detector'")
    tracker_backend: str = Field(..., description="'botsort', 'bytetrack', or 'fallback_iou'")
    is_mock_inference: bool = False
    video_metadata: VideoMetadata
    sampling_fps: float
    sampled_frame_count: int
    total_target_detections: int
    unique_track_count: int
    first_seen_sec: Optional[float] = None
    last_seen_sec: Optional[float] = None
    tracks: List[TrackTrajectory] = Field(default_factory=list)
    events: List[Dict[str, Any]] = Field(default_factory=list)
    context_detections: List[DetectionItem] = Field(default_factory=list)
    total_context_detections: int = 0
    context_tracks: List[TrackTrajectory] = Field(default_factory=list)
    unique_context_track_count: int = 0
    spatial_relationships: List[SpatialRelationshipObservation] = Field(default_factory=list)
    temporal_relationships: List[TemporalRelationshipSummary] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
