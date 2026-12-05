"""Module A: Video Upload, Validation, Safe Storage, and Metadata Extraction."""

from __future__ import annotations

import os
import re
import shutil
import uuid
from pathlib import Path
from typing import BinaryIO, Optional

import cv2

from app.core.config import BasiraConfig
from app.core.logging import get_logger
from app.schemas.video import VideoMetadata, VideoUploadRecord

logger = get_logger("basira.video_upload")


class VideoValidationError(ValueError):
    """Raised when an uploaded video fails format, size, or decoding checks."""


def sanitize_filename(raw_filename: str) -> str:
    """Strips directory components and unsafe characters from an uploaded filename."""
    base = Path(raw_filename or "upload.mp4").name
    cleaned = re.sub(r"[^A-Za-z0-9._\-]", "_", base)
    return cleaned or "upload.mp4"


def _decode_fourcc(fourcc_int: int) -> Optional[str]:
    if fourcc_int <= 0:
        return None
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    text = "".join(c for c in chars if 32 <= ord(c) < 127).strip()
    return text or None


def extract_video_metadata(video_path: Path, original_filename: Optional[str] = None) -> VideoMetadata:
    """Opens a video with OpenCV, verifies at least one readable frame, and extracts metadata."""
    if not video_path.exists() or not video_path.is_file():
        raise VideoValidationError(f"Video file does not exist: {video_path}")

    file_size = video_path.stat().st_size
    if file_size <= 0:
        raise VideoValidationError("Uploaded video file is empty.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError(
            "Unable to open video file. The file may be corrupted or use an unsupported codec."
        )

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc_raw = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)

        # Verify that at least the first frame actually decodes
        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise VideoValidationError(
                "Video stream opened but failed to decode any frames (corrupted or unsupported codec)."
            )

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        # Handle containers where CAP_PROP_FRAME_COUNT is missing or unreliable
        if frame_count <= 0:
            counted = 1
            while True:
                ok_next, _ = cap.read()
                if not ok_next:
                    break
                counted += 1
            frame_count = counted

        duration_sec = (frame_count / fps) if fps > 0.0 else 0.0
    finally:
        cap.release()

    return VideoMetadata(
        filename=original_filename or video_path.name,
        file_size_bytes=file_size,
        duration_sec=round(duration_sec, 4),
        fps=round(fps, 4),
        width=width,
        height=height,
        frame_count=frame_count,
        codec=_decode_fourcc(fourcc_raw),
    )


def validate_and_store_video_stream(
    file_stream: BinaryIO,
    original_filename: str,
    target_class: str,
    config: BasiraConfig,
    description_language: str = "en",
) -> VideoUploadRecord:
    """Validates extension, enforces size cap, stores safely, and extracts metadata."""
    safe_name = sanitize_filename(original_filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in config.allowed_video_extensions:
        allowed = ", ".join(config.allowed_video_extensions)
        raise VideoValidationError(f"Unsupported video format '{ext}'. Allowed formats: {allowed}.")

    job_id = uuid.uuid4().hex[:16]
    uploads_root = (config.storage_dir / "uploads").resolve()
    job_dir = (uploads_root / job_id).resolve()
    if not str(job_dir).startswith(str(uploads_root)):
        raise VideoValidationError("Unsafe storage path detected.")
    job_dir.mkdir(parents=True, exist_ok=True)

    dest_path = (job_dir / f"source{ext}").resolve()
    max_bytes = int(config.max_video_size_mb) * 1024 * 1024

    written = 0
    try:
        with dest_path.open("wb") as out_f:
            while True:
                chunk = file_stream.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise VideoValidationError(
                        f"Video exceeds maximum allowed size of {config.max_video_size_mb} MB."
                    )
                out_f.write(chunk)

        metadata = extract_video_metadata(dest_path, original_filename=safe_name)
    except Exception:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise

    logger.info(
        f"Job {job_id} validated: {metadata.filename} "
        f"({metadata.width}x{metadata.height}, {metadata.fps} FPS, {metadata.duration_sec}s)"
    )
    return VideoUploadRecord(
        job_id=job_id,
        stored_path=str(dest_path),
        metadata=metadata,
        target_class=target_class,
        description_language=description_language,
    )


def register_local_video(
    source_path: Path,
    target_class: str,
    config: BasiraConfig,
    description_language: str = "en",
) -> VideoUploadRecord:
    """Validates and registers an existing local video file into a unique job directory."""
    if not source_path.exists():
        raise VideoValidationError(f"Source video not found: {source_path}")
    with source_path.open("rb") as f:
        return validate_and_store_video_stream(
            file_stream=f,
            original_filename=source_path.name,
            target_class=target_class,
            config=config,
            description_language=description_language,
        )
