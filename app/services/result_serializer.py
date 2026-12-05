"""Phase 3.1 Output Serialization Utilities.

Exports structured Basira artifacts to `output_dir`:
  - detections.json
  - tracking_results.json
  - events.json
  - selected_clips/ (actual ClipSelector frames + manifest.json)
  - vlm_analysis.json
  - final_description.txt (UTF-8 for English & Arabic)
  - metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2

from app.core.logging import get_logger
from app.schemas.result import Phase1TrackingResult
from app.schemas.understanding import Phase2UnderstandingResult, SelectedFrameMeta

logger = get_logger("basira.result_serializer")


def _write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


def export_selected_frames(
    video_path: Path,
    phase2_result: Phase2UnderstandingResult,
    clips_dir: Path,
) -> Dict[str, Any]:
    """Saves the exact frames selected by `ClipSelector` without altering selection logic."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    wanted: Dict[int, SelectedFrameMeta] = {}
    for seg in phase2_result.selected_segments:
        for fmeta in seg.frames:
            wanted[int(fmeta.frame_idx)] = fmeta

    saved_entries: List[Dict[str, Any]] = []
    if wanted and video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            raw_idx = 0
            max_needed = max(wanted.keys())
            try:
                while raw_idx <= max_needed:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    if raw_idx in wanted:
                        meta = wanted[raw_idx]
                        fname = f"frame_{meta.frame_idx:06d}_t{meta.timestamp_sec:.2f}s.jpg"
                        out_img = clips_dir / fname
                        cv2.imwrite(str(out_img), frame)
                        saved_entries.append({
                            "filename": fname,
                            "path": str(out_img),
                            "frame_idx": meta.frame_idx,
                            "timestamp_sec": meta.timestamp_sec,
                            "width": meta.width,
                            "height": meta.height,
                            "reason": meta.reason,
                        })
                    raw_idx += 1
            finally:
                cap.release()

    manifest_path = clips_dir / "manifest.json"
    _write_json(
        manifest_path,
        {
            "job_id": phase2_result.job_id,
            "selected_segment_count": len(phase2_result.selected_segments),
            "saved_frame_count": len(saved_entries),
            "frames": saved_entries,
        },
    )
    return {"clips_dir": str(clips_dir), "manifest_path": str(manifest_path), "saved_frames": saved_entries}


def serialize_pipeline_outputs(
    video_path: Path,
    output_dir: Path,
    phase1_result: Phase1TrackingResult,
    phase2_result: Phase2UnderstandingResult,
    metrics: Dict[str, Any],
) -> Dict[str, str]:
    """Serializes all supported Phase 1 + Phase 2 results into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. detections.json (from tracked observations in Phase1TrackingResult.tracks)
    det_records: List[Dict[str, Any]] = []
    for trk in phase1_result.tracks:
        for idx, ts in enumerate(trk.timestamps_sec):
            bbox = trk.bbox_history[idx] if idx < len(trk.bbox_history) else None
            bbox_norm = trk.bbox_norm_history[idx] if idx < len(trk.bbox_norm_history) else None
            conf = trk.confidences[idx] if idx < len(trk.confidences) else trk.peak_confidence
            det_records.append({
                "timestamp_sec": ts,
                "track_id": trk.track_id,
                "object_uid": trk.object_uid,
                "class_id": trk.class_id,
                "class_name": trk.class_name,
                "bbox": bbox,
                "bbox_norm": bbox_norm,
                "confidence": conf,
            })
    det_records.sort(key=lambda r: (r["timestamp_sec"], r["track_id"]))
    detections_path = _write_json(
        output_dir / "detections.json",
        {
            "job_id": phase1_result.job_id,
            "source": "Phase1TrackingResult.tracks",
            "note": "Contains confirmed tracked target observations; raw untracked per-frame detections are not retained by Phase1TrackingResult.",
            "detector_backend": phase1_result.detector_backend,
            "is_mock_inference": phase1_result.is_mock_inference,
            "target_class": phase1_result.target_class,
            "target_class_id": phase1_result.target_class_id,
            "total_target_detections": phase1_result.total_target_detections,
            "records": det_records,
        },
    )

    # 2. tracking_results.json
    tracking_path = _write_json(
        output_dir / "tracking_results.json",
        {
            "job_id": phase1_result.job_id,
            "tracker_backend": phase1_result.tracker_backend,
            "is_mock_inference": phase1_result.is_mock_inference,
            "unique_track_count": phase1_result.unique_track_count,
            "first_seen_sec": phase1_result.first_seen_sec,
            "last_seen_sec": phase1_result.last_seen_sec,
            "video_metadata": phase1_result.video_metadata.dict(),
            "tracks": [t.dict() for t in phase1_result.tracks],
        },
    )

    # 3. events.json
    events_path = _write_json(
        output_dir / "events.json",
        {
            "job_id": phase2_result.job_id,
            "temporal_events": [e.dict() for e in phase2_result.temporal_events],
            "phase1_lifecycle_events": phase1_result.events,
        },
    )

    # 4. selected_clips/
    clips_info = export_selected_frames(
        video_path=video_path,
        phase2_result=phase2_result,
        clips_dir=output_dir / "selected_clips",
    )

    # 5. vlm_analysis.json
    vlm_path = _write_json(
        output_dir / "vlm_analysis.json",
        {
            "job_id": phase2_result.job_id,
            "vlm_model_id": phase2_result.vlm_model_id,
            "is_mock_vlm": phase2_result.is_mock_vlm,
            "selected_segments": [s.dict() for s in phase2_result.selected_segments],
            "vlm_analysis": phase2_result.vlm_analysis.dict(),
            "evidence_claims": [c.dict() for c in phase2_result.evidence_claims],
            "warnings": phase2_result.warnings,
        },
    )

    # 6. final_description.txt
    desc_path = output_dir / "final_description.txt"
    desc_path.write_text(phase2_result.final_description, encoding="utf-8")

    # 7. metrics.json
    metrics_path = _write_json(output_dir / "metrics.json", metrics)

    logger.info(f"Serialized Phase 3.1 outputs to '{output_dir}'.")
    return {
        "detections_json": detections_path,
        "tracking_results_json": tracking_path,
        "events_json": events_path,
        "selected_clips_dir": clips_info["clips_dir"],
        "selected_clips_manifest": clips_info["manifest_path"],
        "vlm_analysis_json": vlm_path,
        "final_description_txt": str(desc_path),
        "metrics_json": metrics_path,
    }
