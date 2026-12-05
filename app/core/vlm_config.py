"""Phase 2 Video Understanding & VLM Configuration.

Kept separate from `app/core/config.py` so Phase 1 configuration remains untouched.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    return float(raw) if raw not in (None, "") else default


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    return int(raw) if raw not in (None, "") else default


@dataclass
class Phase2Config:
    """Configurable settings for Temporal Event Extraction, Clip Selection, VLM, and Description."""

    # --- Module E: Temporal Event Extraction ---
    movement_norm_threshold: float = 0.08
    vertical_pickup_norm_threshold: float = 0.06
    edge_margin_norm: float = 0.04
    disappearance_min_gap_sec: float = field(default_factory=lambda: _env_float("EVENT_DISAPPEARANCE_MIN_GAP_SEC", 2.0))
    interaction_min_observations: int = field(default_factory=lambda: _env_int("EVENT_INTERACTION_MIN_OBS", 2))

    # --- Module F: Relevant Clip & Frame Selection ---
    pre_context_sec: float = field(default_factory=lambda: _env_float("CLIP_PRE_CONTEXT_SEC", 1.0))
    post_context_sec: float = field(default_factory=lambda: _env_float("CLIP_POST_CONTEXT_SEC", 1.0))
    merge_gap_sec: float = field(default_factory=lambda: _env_float("CLIP_MERGE_GAP_SEC", 1.0))
    max_vlm_frames: int = field(default_factory=lambda: _env_int("MAX_VLM_FRAMES", 16))
    clip_sample_fps: float = field(default_factory=lambda: _env_float("CLIP_SAMPLE_FPS", 2.0))
    fallback_frame_count: int = field(default_factory=lambda: _env_int("CLIP_FALLBACK_FRAMES", 6))
    min_frame_spacing_sec: float = field(default_factory=lambda: _env_float("CLIP_MIN_FRAME_SPACING_SEC", 0.35))
    timeline_coverage_safeguard: bool = field(default_factory=lambda: _env_bool("CLIP_TIMELINE_COVERAGE_SAFEGUARD", True))
    complete_coverage_max_tail_gap_sec: float = field(default_factory=lambda: _env_float("COMPLETE_COVERAGE_MAX_TAIL_GAP_SEC", 2.5))

    # --- Module G: Vision-Language Model (Configurable) ---
    vlm_model_id: str = field(default_factory=lambda: os.environ.get("VLM_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct"))
    vlm_quantization: str = field(default_factory=lambda: os.environ.get("VLM_QUANTIZATION", "4bit").lower())
    vlm_torch_dtype: str = field(default_factory=lambda: os.environ.get("VLM_TORCH_DTYPE", "auto").lower())
    vlm_max_new_tokens: int = field(default_factory=lambda: _env_int("VLM_MAX_NEW_TOKENS", 1024))
    vlm_temperature: float = field(default_factory=lambda: _env_float("VLM_TEMPERATURE", 0.1))
    vlm_max_image_side: int = field(default_factory=lambda: _env_int("VLM_MAX_IMAGE_SIDE", 448))
    vlm_min_pixels: int = field(default_factory=lambda: _env_int("VLM_MIN_PIXELS", 200704))
    vlm_max_pixels: int = field(default_factory=lambda: _env_int("VLM_MAX_PIXELS", 401408))
    vlm_chunk_size: int = field(default_factory=lambda: _env_int("VLM_CHUNK_SIZE", 4))
    vlm_min_chunk_size: int = field(default_factory=lambda: _env_int("VLM_MIN_CHUNK_SIZE", 1))
    vlm_max_oom_retries: int = field(default_factory=lambda: _env_int("VLM_MAX_OOM_RETRIES", 3))
    vlm_max_validation_retries: int = field(default_factory=lambda: _env_int("VLM_MAX_VALIDATION_RETRIES", 1))
    enable_interaction_crops: bool = field(default_factory=lambda: _env_bool("VLM_ENABLE_INTERACTION_CROPS", False))
    vlm_interaction_crop_max_side: int = field(default_factory=lambda: _env_int("VLM_INTERACTION_CROP_MAX_SIDE", 672))
    vlm_max_interaction_crops: int = field(default_factory=lambda: _env_int("VLM_MAX_INTERACTION_CROPS", 1))
    vlm_gpu_max_memory_fraction: float = field(default_factory=lambda: _env_float("VLM_GPU_MAX_MEMORY_FRACTION", 0.80))
    sequential_gpu_offload: bool = field(default_factory=lambda: _env_bool("SEQUENTIAL_GPU_OFFLOAD", True))
    allow_mock_vlm_fallback: bool = field(default_factory=lambda: _env_bool("ALLOW_MOCK_VLM_FALLBACK", False))

    # --- Module H: Description Generator ---
    default_language: str = field(default_factory=lambda: os.environ.get("DESCRIPTION_LANGUAGE", "en").lower())


def get_phase2_config() -> Phase2Config:
    return Phase2Config()
