"""Phase 1 Functional MVP Orchestrator.

Wires together:
  Module A: Video Upload & Validation (`video_upload`)
  Module B: Timestamped Frame Sampling (`video_preprocessor`)
  Module C: Custom YOLO11 Detection / Test-only MockDetectionService (`detection_service`)
  Module D: Job-scoped BoT-SORT + CameraTrackingSession (`tracking_service`)
  Persistence: MemoryStore + EventPipeline (`memory_store`, `event_adapter`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from app.core.config import BasiraConfig
from app.core.logging import get_logger
from app.schemas.result import DetectionItem, Phase1TrackingResult, TrackTrajectory
from app.services.detection_service import BaseDetectionService, build_detection_service
from app.services.event_adapter import EventPipeline
from app.services.memory_store import ObjectMemoryService
from app.services.context_tracking_service import ContextTrackingSession
from app.services.scene_relationship_service import SceneRelationshipAnalyzer
from app.services.tracking_service import CameraTrackingSession
from app.services.video_preprocessor import iter_sampled_frames
from app.services.video_upload import register_local_video

logger = get_logger("basira.pipeline_mvp")


def run_phase1_mvp(
    video_path: Path,
    target_class: str,
    config: BasiraConfig,
    detector: Optional[BaseDetectionService] = None,
    persist_memory: bool = True,
) -> Phase1TrackingResult:
    """Executes the end-to-end Phase 1 video detection & tracking pipeline."""
    upload_rec = register_local_video(
        source_path=video_path,
        target_class=target_class,
        config=config,
    )
    det_service = detector or build_detection_service(config)
    target_class_id, canonical_name = det_service.resolve_target(target_class)

    session = CameraTrackingSession(
        job_id=upload_rec.job_id,
        target_class_id=target_class_id,
        target_class_name=canonical_name,
        config=config,
    )
    ctx_session = ContextTrackingSession(
        job_id=upload_rec.job_id,
        class_names=det_service.class_names,
        config=config,
    )
    rel_analyzer = SceneRelationshipAnalyzer(config)

    memory_service: Optional[ObjectMemoryService] = None
    event_pipeline: Optional[EventPipeline] = None
    if persist_memory and config.enable_object_memory:
        memory_service = ObjectMemoryService(config)
        event_pipeline = EventPipeline(memory_service)

    sampled_count = 0
    total_detections = 0
    collected_events = []
    collected_context_detections = []

    try:
        for sampled in iter_sampled_frames(Path(upload_rec.stored_path), sampling_fps=config.sampling_fps):
            sampled_count += 1
            frame_dets = det_service.detect_frame(
                sampled_frame=sampled,
                target_class_id=target_class_id,
                canonical_class_name=canonical_name,
            )
            total_detections += len(frame_dets.candidates)
            for ctx in frame_dets.context_candidates:
                collected_context_detections.append(
                    DetectionItem(
                        class_id=int(ctx["class_id"]),
                        class_name=str(ctx["class_name"]),
                        confidence=float(ctx["confidence"]),
                        bbox=[float(v) for v in ctx["bbox"]],
                        bbox_norm=[float(v) for v in ctx["bbox_norm"]],
                        timestamp_sec=float(ctx.get("timestamp_sec", sampled.timestamp_sec)),
                        sampled_frame_idx=int(ctx.get("sampled_frame_idx", sampled.sampled_idx)),
                        raw_frame_idx=int(ctx.get("raw_frame_idx", sampled.raw_frame_idx)),
                    )
                )
            trk_meta = session.update(sampled.frame_bgr, frame_dets)
            ctx_meta = ctx_session.update(sampled.frame_bgr, frame_dets)
            rel_analyzer.analyze_frame(
                sampled_frame_idx=sampled.sampled_idx,
                raw_frame_idx=sampled.raw_frame_idx,
                timestamp_sec=sampled.timestamp_sec,
                target_detections=trk_meta["detections"],
                context_detections=ctx_meta["detections"],
            )
            if event_pipeline is not None:
                evts = event_pipeline.submit(trk_meta, timestamp_sec=sampled.timestamp_sec)
                collected_events.extend(evts)
    finally:
        if event_pipeline is not None:
            event_pipeline.close()
        if memory_service is not None:
            memory_service.close()

    trajectories = [TrackTrajectory(**t) for t in session.export_trajectories()]
    context_trajectories = [TrackTrajectory(**t) for t in ctx_session.export_trajectories()]
    temporal_rels = rel_analyzer.export_temporal_summaries()
    first_seen = min((t.first_seen_sec for t in trajectories), default=None)
    last_seen = max((t.last_seen_sec for t in trajectories), default=None)

    warnings = []
    if det_service.is_mock:
        warnings.append(
            "Temporary MockDetectionService was used; results do NOT represent real YOLO11 best.pt inference."
        )
    if session.tracker_backend == "fallback_iou":
        warnings.append(
            "FallbackIoUTracker was used because Ultralytics BoT-SORT is unavailable in this environment."
        )

    return Phase1TrackingResult(
        job_id=upload_rec.job_id,
        target_class=canonical_name,
        target_class_id=target_class_id,
        detector_backend=det_service.backend_name,
        tracker_backend=session.tracker_backend,
        is_mock_inference=det_service.is_mock,
        video_metadata=upload_rec.metadata,
        sampling_fps=config.sampling_fps,
        sampled_frame_count=sampled_count,
        total_target_detections=total_detections,
        unique_track_count=len(trajectories),
        first_seen_sec=first_seen,
        last_seen_sec=last_seen,
        tracks=trajectories,
        events=collected_events,
        context_detections=collected_context_detections,
        total_context_detections=len(collected_context_detections),
        context_tracks=context_trajectories,
        unique_context_track_count=len(context_trajectories),
        spatial_relationships=rel_analyzer.observations,
        temporal_relationships=temporal_rels,
        warnings=warnings,
    )
