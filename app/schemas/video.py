"""Pydantic schemas for video upload, metadata, and preprocessing."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class VideoMetadata(BaseModel):
    """Extracted technical metadata of an uploaded video."""

    filename: str
    file_size_bytes: int
    duration_sec: float = Field(..., ge=0.0)
    fps: float = Field(..., ge=0.0)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    frame_count: int = Field(..., ge=0)
    codec: Optional[str] = None


class VideoUploadRecord(BaseModel):
    """Validated video job record created by Module A."""

    job_id: str
    stored_path: str
    metadata: VideoMetadata
    target_class: str
    description_language: str = "en"
