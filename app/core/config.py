"""Centralized configuration for Basira Video Understanding Engine.

Adapted from `BasiraConfig` in `basira_phase3_step2.ipynb` to support
offline uploaded video jobs, configurable `MODEL_PATH` (`models/best.pt`),
and configurable dataset/class-name YAML paths without hardcoding COCO classes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]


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


def _resolve_device(raw_device: Optional[str]) -> str:
    if raw_device and raw_device.strip().lower() != "auto":
        return raw_device.strip()
    try:
        import torch  # type: ignore
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _resolve_path(raw: str, base: Path = PROJECT_ROOT) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p)


@dataclass
class BasiraConfig:
    """Runtime settings for Basira Video Understanding Engine."""

    # --- Paths & Model Configuration ---
    project_root: Path = PROJECT_ROOT
    model_path: Path = field(
        default_factory=lambda: _resolve_path(os.environ.get("MODEL_PATH", "models/best.pt"))
    )
    dataset_yaml_path: Path = field(
        default_factory=lambda: _resolve_path(os.environ.get("DATASET_YAML_PATH", "models/data.yaml"))
    )
    class_names_path: Optional[Path] = field(
        default_factory=lambda: (
            _resolve_path(os.environ["CLASS_NAMES_PATH"])
            if os.environ.get("CLASS_NAMES_PATH", "").strip()
            else None
        )
    )
    tracker_config_path: Path = field(
        default_factory=lambda: _resolve_path(
            os.environ.get("TRACKER_CONFIG_PATH", "configs/basira_botsort.yaml")
        )
    )
    storage_dir: Path = field(
        default_factory=lambda: _resolve_path(os.environ.get("STORAGE_DIR", "app/storage"))
    )

    # --- Video Upload & Validation (Module A) ---
    max_video_size_mb: int = field(default_factory=lambda: _env_int("MAX_VIDEO_SIZE_MB", 500))
    allowed_video_extensions: Tuple[str, ...] = field(
        default_factory=lambda: tuple(
            ext.strip().lower()
            for ext in os.environ.get("ALLOWED_VIDEO_EXTENSIONS", ".mp4,.avi,.mov").split(",")
            if ext.strip()
        )
    )

    # --- Video Preprocessing & Sampling (Module B) ---
    sampling_fps: float = field(default_factory=lambda: _env_float("SAMPLING_FPS", 2.0))

    # --- Detection (Module C) ---
    conf_threshold: float = field(default_factory=lambda: _env_float("CONF_THRESHOLD", 0.35))
    iou_threshold: float = field(default_factory=lambda: _env_float("IOU_THRESHOLD", 0.45))
    img_size: int = field(default_factory=lambda: _env_int("IMG_SIZE", 640))
    use_half_precision: bool = field(default_factory=lambda: _env_bool("USE_HALF_PRECISION", True))
    allow_mock_fallback: bool = field(default_factory=lambda: _env_bool("ALLOW_MOCK_FALLBACK", False))
    device: str = field(default_factory=lambda: _resolve_device(os.environ.get("DEVICE", "auto")))

    # --- False-Positive & Reliability Safeguards (Preserved from Notebook) ---
    enable_competing_class_filter: bool = True
    competing_iou_threshold: float = 0.50
    competing_conf_margin: float = 0.05
    min_box_area_ratio: float = 0.0010
    max_box_area_ratio: float = 0.95
    strong_conf_bypass: float = 0.72

    # --- Multi-Object Tracking (Module D, Reused from Notebook) ---
    tracker_type: str = field(default_factory=lambda: os.environ.get("TRACKER_TYPE", "botsort").lower())
    enable_camera_motion_compensation: bool = field(
        default_factory=lambda: _env_bool("ENABLE_CAMERA_MOTION_COMPENSATION", True)
    )
    enable_appearance_matching: bool = field(
        default_factory=lambda: _env_bool("ENABLE_APPEARANCE_MATCHING", True)
    )
    track_high_thresh: float = 0.40
    track_low_thresh: float = 0.12
    # Continuation: a target the tracker is already following keeps being reported while its
    # detection confidence sags, as long as the new box sits where the object was. Without this
    # a run of low-confidence samples reads as the object vanishing and coming back.
    track_continuation_floor: float = field(
        default_factory=lambda: _env_float("TRACK_CONTINUATION_FLOOR", 0.05)
    )
    track_continuation_gate: float = field(
        default_factory=lambda: _env_float("TRACK_CONTINUATION_GATE", 0.12)
    )
    # Tiled detection: a target that occupies few pixels in the full frame can be scored
    # on an overlapping tile grid instead. The rule is geometric (grid + overlap), not
    # positional, so nothing here knows where any particular object sits.
    tiled_detection: bool = field(default_factory=lambda: _env_bool("TILED_DETECTION", False))
    tile_grid: int = field(default_factory=lambda: _env_int("TILE_GRID", 2))
    tile_overlap: float = field(default_factory=lambda: _env_float("TILE_OVERLAP", 0.25))
    new_track_thresh: float = 0.50
    track_buffer: int = field(default_factory=lambda: _env_int("TRACK_BUFFER_FRAMES", 15))
    match_thresh: float = 0.85
    confirm_hits_required: int = 1  # At 2 FPS offline sampling, confirm on 1st valid detection
    recovery_min_score: float = field(default_factory=lambda: _env_float("RECOVERY_MIN_SCORE", 0.52))
    max_recovery_center_dist: float = field(
        default_factory=lambda: _env_float("MAX_RECOVERY_CENTER_DIST", 1.35)
    )
    min_appearance_sim: float = 0.45
    appearance_ema_alpha: float = 0.25
    trail_max_length: int = 50
    session_ttl_sec: float = 3600.0

    # --- Object Memory & Event Recording (Phase 3 Notebook Foundation) ---
    enable_object_memory: bool = True
    memory_db_filename: str = field(
        default_factory=lambda: os.environ.get("MEMORY_DB_FILENAME", "basira_memory.db")
    )
    memory_frames_dirname: str = field(
        default_factory=lambda: os.environ.get("MEMORY_FRAMES_DIRNAME", "memory_frames")
    )
    missing_event_min_frames: int = 2
    moved_event_norm_thresh: float = 0.15
    memory_queue_maxsize: int = 64
    memory_flush_interval_sec: float = 0.10
    observation_sample_hz: float = 2.0

    # --- Phase 2: Context Tracking & Scene Relationships ---
    rel_near_dist_norm: float = field(default_factory=lambda: _env_float("REL_NEAR_DIST_NORM", 0.25))
    rel_max_pair_dist_norm: float = field(default_factory=lambda: _env_float("REL_MAX_PAIR_DIST_NORM", 0.60))
    rel_overlap_iou_thresh: float = field(default_factory=lambda: _env_float("REL_OVERLAP_IOU_THRESH", 0.05))
    rel_containment_thresh: float = field(default_factory=lambda: _env_float("REL_CONTAINMENT_THRESH", 0.75))
    rel_direction_margin_norm: float = field(default_factory=lambda: _env_float("REL_DIRECTION_MARGIN_NORM", 0.05))

    def ensure_directories(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "uploads").mkdir(parents=True, exist_ok=True)


def get_config() -> BasiraConfig:
    cfg = BasiraConfig()
    cfg.ensure_directories()
    return cfg
