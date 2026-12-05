"""Phase 3.1 Notebook Integration Adapter.

Provides `run_basira_notebook_pipeline()` as a thin, synchronous orchestrator for
Kaggle / Jupyter notebooks without duplicating Phase 1 or Phase 2 services or
requiring FastAPI / background job workers.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from pydantic import BaseModel, Field

from app.core.config import BasiraConfig
from app.core.logging import get_logger
from app.core.vlm_config import Phase2Config
from app.schemas.result import Phase1TrackingResult
from app.schemas.understanding import Phase2UnderstandingResult
from app.services.detection_service import BaseDetectionService, build_detection_service
from app.services.pipeline_mvp import run_phase1_mvp
from app.services.pipeline_understanding import run_phase2_understanding
from app.services.result_serializer import serialize_pipeline_outputs
from app.services.video_annotator import render_annotated_video
from app.services.video_upload import VideoValidationError
from app.services.vlm_service import BaseVLMService

logger = get_logger("basira.notebook_runner")


class BasiraNotebookResult(BaseModel):
    """Structured return object for notebook visualization and artifact inspection."""

    phase1_result: Phase1TrackingResult
    phase2_result: Phase2UnderstandingResult
    output_dir: str
    output_files: Dict[str, str] = Field(default_factory=dict)
    annotated_video_info: Dict[str, Any] = Field(default_factory=dict)
    metrics: Dict[str, Any] = Field(default_factory=dict)


def _gpu_snapshot() -> Dict[str, Optional[float]]:
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return {
                "cuda_available": False,
                "device_name": None,
                "allocated_mb": None,
                "reserved_mb": None,
                "peak_allocated_mb": None,
            }
        torch.cuda.synchronize()
        return {
            "cuda_available": True,
            "device_name": torch.cuda.get_device_name(0),
            "allocated_mb": round(torch.cuda.memory_allocated() / (1024 ** 2), 2),
            "reserved_mb": round(torch.cuda.memory_reserved() / (1024 ** 2), 2),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        }
    except ImportError:
        return {
            "cuda_available": False,
            "device_name": None,
            "allocated_mb": None,
            "reserved_mb": None,
            "peak_allocated_mb": None,
        }


def run_basira_notebook_pipeline(
    video_path: str | Path,
    output_dir: str | Path,
    target_class: str = "Mobile Phone",
    language: str = "en",
    storage_dir: Optional[str | Path] = None,
    model_path: Optional[str | Path] = None,
    dataset_yaml_path: Optional[str | Path] = None,
    tracker_config_path: Optional[str | Path] = None,
    sampling_fps: float = 2.0,
    conf_threshold: float = 0.35,
    max_vlm_frames: int = 16,
    vlm_model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    vlm_quantization: str = "4bit",
    render_video: bool = True,
    allow_mock_for_testing: bool = False,
    detector: Optional[BaseDetectionService] = None,
    vlm_service: Optional[BaseVLMService] = None,
    phase2_config: Optional[Phase2Config] = None,
    progress_callback: Optional[Callable[[str, str], None]] = None,
    keep_vlm_loaded: bool = False,
) -> BasiraNotebookResult:
    """Executes the complete Basira Phase 1 + Phase 2 pipeline and exports all artifacts.

    Optional server-oriented arguments (defaults keep the original notebook behavior):
      phase2_config: reuse an existing Phase2Config (must match a passed `vlm_service`).
      progress_callback: `cb(stage, state)` with state 'started'/'completed' at real stage boundaries.
      keep_vlm_loaded: do not unload the VLM after the run (a persistent API worker reuses it).
    """
    def _notify(stage: str, state: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(stage, state)
            except Exception:
                logger.warning("progress_callback raised; ignored", exc_info=True)

    src_video = Path(video_path)
    if not src_video.exists() or not src_video.is_file():
        raise VideoValidationError(f"Input video file not found: {src_video}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    log_path = out_path / "execution.log"

    # Attach file handler to parent 'basira' logger so all modules log to execution.log
    basira_root_logger = logging.getLogger("basira")
    file_handler = logging.FileHandler(str(log_path), mode="w", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    basira_root_logger.addHandler(file_handler)

    t_total_start = time.perf_counter()
    try:
        # Build strict configurations (no silent mock fallbacks unless explicitly requested for tests)
        p1_kwargs: Dict[str, Any] = {
            "sampling_fps": float(sampling_fps),
            "conf_threshold": float(conf_threshold),
            "allow_mock_fallback": bool(allow_mock_for_testing),
        }
        if storage_dir is not None:
            p1_kwargs["storage_dir"] = Path(storage_dir)
        if model_path is not None:
            p1_kwargs["model_path"] = Path(model_path)
        if dataset_yaml_path is not None:
            p1_kwargs["dataset_yaml_path"] = Path(dataset_yaml_path)
        if tracker_config_path is not None:
            p1_kwargs["tracker_config_path"] = Path(tracker_config_path)

        p1_cfg = BasiraConfig(**p1_kwargs)
        p1_cfg.ensure_directories()

        p2_cfg = phase2_config or Phase2Config(
            max_vlm_frames=int(max_vlm_frames),
            vlm_model_id=vlm_model_id,
            vlm_quantization=vlm_quantization.lower(),
            sequential_gpu_offload=True,
            allow_mock_vlm_fallback=bool(allow_mock_for_testing),
            default_language=language.lower(),
        )

        logger.info(
            f"Starting Basira Notebook Pipeline: video={src_video.name}, "
            f"target_class='{target_class}', language='{language}', mock_allowed={allow_mock_for_testing}"
        )

        # --- Stage 1: Phase 1 Detection & BoT-SORT Tracking ---
        t_p1_start = time.perf_counter()
        _notify("detection_tracking", "started")
        det = detector or build_detection_service(p1_cfg)
        try:
            p1_res = run_phase1_mvp(
                video_path=src_video,
                target_class=target_class,
                config=p1_cfg,
                detector=det,
                persist_memory=True,
            )
            gpu_after_p1_infer = _gpu_snapshot()
        finally:
            if p2_cfg.sequential_gpu_offload:
                det.unload()
        phase1_sec = round(time.perf_counter() - t_p1_start, 3)
        _notify("detection_tracking", "completed")
        gpu_after_yolo_unload = _gpu_snapshot()

        if not allow_mock_for_testing and (p1_res.is_mock_inference or p1_res.tracker_backend == "fallback_iou"):
            raise RuntimeError(
                f"Strict real-model mode violated: detector={p1_res.detector_backend}, "
                f"tracker={p1_res.tracker_backend}."
            )

        # --- Stage 2: Annotated Video Rendering ---
        annotated_info: Dict[str, Any] = {}
        annotated_path = out_path / "annotated_video.mp4"
        if render_video:
            annotated_info = render_annotated_video(
                video_path=src_video,
                tracks=p1_res.tracks,
                output_path=annotated_path,
                sampling_fps=p1_cfg.sampling_fps,
            )

        # --- Stage 3: Phase 2 Understanding (reuses p1_res; does NOT re-run Phase 1) ---
        t_p2_start = time.perf_counter()
        p2_res = run_phase2_understanding(
            video_path=src_video,
            target_class=p1_res.target_class,
            phase1_config=p1_cfg,
            phase2_config=p2_cfg,
            language=language,
            vlm_service=vlm_service,
            phase1_result=p1_res,
            progress_callback=progress_callback,
            unload_vlm=(False if keep_vlm_loaded else None),
        )
        phase2_sec = round(time.perf_counter() - t_p2_start, 3)
        gpu_after_qwen_unload = _gpu_snapshot()

        if not allow_mock_for_testing and p2_res.is_mock_vlm:
            raise RuntimeError("Strict real-model mode violated: MockVLMService was used.")

        total_sec = round(time.perf_counter() - t_total_start, 3)
        selected_frame_count = sum(len(seg.frames) for seg in p2_res.selected_segments)
        metrics: Dict[str, Any] = {
            "job_id": p1_res.job_id,
            "total_execution_sec": total_sec,
            "phase1_yolo_tracking_sec": phase1_sec,
            "phase2_vlm_understanding_sec": phase2_sec,
            "processed_sampled_frames": p1_res.sampled_frame_count,
            "selected_vlm_frames": selected_frame_count,
            "total_target_detections": p1_res.total_target_detections,
            "unique_track_count": p1_res.unique_track_count,
            "temporal_events_count": len(p2_res.temporal_events),
            "detector_backend": p1_res.detector_backend,
            "tracker_backend": p1_res.tracker_backend,
            "vlm_model_id": p2_res.vlm_model_id,
            "is_mock_inference": p1_res.is_mock_inference,
            "is_mock_vlm": p2_res.is_mock_vlm,
            "gpu_device": gpu_after_p1_infer.get("device_name"),
            "peak_gpu_memory_mb": gpu_after_p1_infer.get("peak_allocated_mb"),
            "gpu_after_phase1_infer": gpu_after_p1_infer,
            "gpu_after_yolo_unload": gpu_after_yolo_unload,
            "gpu_after_qwen_unload": gpu_after_qwen_unload,
        }

        output_files = serialize_pipeline_outputs(
            video_path=src_video,
            output_dir=out_path,
            phase1_result=p1_res,
            phase2_result=p2_res,
            metrics=metrics,
        )
        if render_video and annotated_path.exists():
            output_files["annotated_video_mp4"] = str(annotated_path)
        output_files["execution_log"] = str(log_path)

        logger.info(f"Basira Notebook Pipeline completed in {total_sec}s.")
        return BasiraNotebookResult(
            phase1_result=p1_res,
            phase2_result=p2_res,
            output_dir=str(out_path),
            output_files=output_files,
            annotated_video_info=annotated_info,
            metrics=metrics,
        )
    finally:
        basira_root_logger.removeHandler(file_handler)
        file_handler.close()
