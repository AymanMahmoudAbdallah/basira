"""Module B: Streaming OpenCV Video Preprocessing & Timestamped Frame Sampling.

Decodes frames sequentially without loading the entire video into RAM,
preserving original container timestamps (including VFR streams via CAP_PROP_POS_MSEC).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from app.core.logging import get_logger
from app.services.video_upload import VideoValidationError

logger = get_logger("basira.video_preprocessor")


@dataclass
class SampledFrame:
    """A single decoded video frame with preserved timestamps."""

    sampled_idx: int
    raw_frame_idx: int
    timestamp_sec: float
    frame_bgr: np.ndarray


def iter_sampled_frames(
    video_path: Path,
    sampling_fps: float = 2.0,
    max_frames: Optional[int] = None,
) -> Iterator[SampledFrame]:
    """Streams sampled BGR frames from `video_path` with preserved timestamps.

    Args:
        video_path: Path to the validated video file.
        sampling_fps: Target sampling rate in frames per second (e.g. 2.0).
            If <= 0 or >= native FPS, yields every decoded frame.
        max_frames: Optional safety cap on yielded frames.
    """
    if not video_path.exists():
        raise VideoValidationError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError(f"Failed to open video for preprocessing: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    sample_interval_sec = (1.0 / sampling_fps) if sampling_fps > 0.0 else 0.0

    raw_idx = 0
    sampled_idx = 0
    next_sample_ts = 0.0
    last_ts = -1.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if pos_msec > 0.0 or raw_idx == 0:
                ts_sec = pos_msec / 1000.0
            elif native_fps > 0.0:
                ts_sec = raw_idx / native_fps
            else:
                ts_sec = last_ts + (1.0 / 30.0 if last_ts >= 0 else 0.0)

            # Guard against duplicate/non-monotonic container timestamps
            if ts_sec <= last_ts and native_fps > 0.0:
                ts_sec = raw_idx / native_fps
            last_ts = ts_sec

            should_yield = (
                sample_interval_sec <= 0.0
                or sampled_idx == 0
                or (ts_sec + 1e-6) >= next_sample_ts
            )

            if should_yield:
                yield SampledFrame(
                    sampled_idx=sampled_idx,
                    raw_frame_idx=raw_idx,
                    timestamp_sec=round(ts_sec, 4),
                    frame_bgr=frame,
                )
                sampled_idx += 1
                if sample_interval_sec > 0.0:
                    while next_sample_ts <= ts_sec + 1e-6:
                        next_sample_ts += sample_interval_sec
                if max_frames is not None and sampled_idx >= max_frames:
                    break

            raw_idx += 1
    finally:
        cap.release()
        logger.info(
            f"Preprocessed {video_path.name}: yielded {sampled_idx} frames "
            f"from {raw_idx} decoded frames (target sampling_fps={sampling_fps})."
        )
