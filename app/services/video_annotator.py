"""Phase 3.1 Annotated Video Renderer.

Renders `annotated_video.mp4` from the original input video and `Phase1TrackingResult.tracks`
without duplicating YOLO detection or BoT-SORT tracking.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2

from app.core.logging import get_logger
from app.schemas.result import TrackTrajectory
from app.services.video_upload import VideoValidationError

logger = get_logger("basira.video_annotator")

_PALETTE: List[Tuple[int, int, int]] = [
    (46, 204, 113),
    (52, 152, 219),
    (231, 76, 60),
    (241, 196, 15),
    (155, 89, 182),
    (26, 188, 156),
    (230, 126, 34),
]


def _color_for_track(track_id: int) -> Tuple[int, int, int]:
    return _PALETTE[abs(int(track_id)) % len(_PALETTE)]


def _active_boxes_at_timestamp(
    tracks: List[TrackTrajectory],
    ts_sec: float,
    max_hold_sec: float,
) -> List[Dict[str, Any]]:
    """Finds the most recent sampled observation for each track within `max_hold_sec`."""
    active: List[Dict[str, Any]] = []
    for trk in tracks:
        if not trk.timestamps_sec or not trk.bbox_history:
            continue
        best_idx = -1
        best_dt = float("inf")
        for idx, obs_ts in enumerate(trk.timestamps_sec):
            dt = ts_sec - float(obs_ts)
            # Match observations at or slightly before current frame, or nearest within half-step
            if -0.05 <= dt <= max_hold_sec and abs(dt) < best_dt:
                best_dt = abs(dt)
                best_idx = idx
        if best_idx >= 0 and best_idx < len(trk.bbox_history):
            conf = (
                trk.confidences[best_idx]
                if best_idx < len(trk.confidences)
                else trk.peak_confidence
            )
            active.append({
                "track_id": trk.track_id,
                "class_name": trk.class_name,
                "bbox": trk.bbox_history[best_idx],
                "confidence": conf,
            })
    return active


def render_annotated_video(
    video_path: Path,
    tracks: List[TrackTrajectory],
    output_path: Path,
    sampling_fps: float = 2.0,
) -> Dict[str, Any]:
    """Renders bounding boxes, class names, confidence scores, and Track IDs onto `output_path`."""
    if not video_path.exists():
        raise VideoValidationError(f"Input video not found for annotation: {video_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError(f"Unable to open video for annotation: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0:
        fps = 10.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    max_hold_sec = (1.0 / max(0.5, float(sampling_fps))) + 0.05
    writer = None
    frames_written = 0
    annotated_frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break

            if writer is None:
                if width <= 0 or height <= 0:
                    height, width = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError(f"OpenCV VideoWriter failed to open '{output_path}'.")

            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            ts_sec = (pos_msec / 1000.0) if (pos_msec > 0.0 or frames_written == 0) else (frames_written / fps)

            boxes = _active_boxes_at_timestamp(tracks, ts_sec, max_hold_sec=max_hold_sec)
            if boxes:
                annotated_frames += 1

            for item in boxes:
                x1, y1, x2, y2 = [int(round(v)) for v in item["bbox"]]
                x1 = max(0, min(width - 1, x1))
                y1 = max(0, min(height - 1, y1))
                x2 = max(x1 + 1, min(width, x2))
                y2 = max(y1 + 1, min(height, y2))
                color = _color_for_track(item["track_id"])

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"ID:{item['track_id']} {item['class_name']} {item['confidence']:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                ty = max(th + 6, y1)
                cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
                cv2.putText(
                    frame,
                    label,
                    (x1 + 3, ty - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            # Timestamp overlay in top-left corner
            cv2.putText(
                frame,
                f"t={ts_sec:.2f}s",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
            frames_written += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if frames_written == 0:
        raise VideoValidationError(f"No readable frames found while annotating '{video_path}'.")

    logger.info(
        f"Rendered annotated video '{output_path.name}' ({frames_written} frames, "
        f"{annotated_frames} with active track boxes)."
    )
    return {
        "output_path": str(output_path),
        "frames_written": frames_written,
        "annotated_frames": annotated_frames,
        "fps": round(fps, 3),
        "width": width,
        "height": height,
    }
