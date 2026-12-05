"""Adapter between the HTTP API and the existing Basira pipeline.

This module does NOT reimplement any pipeline stage. It builds the same strict
(non-mock) BasiraConfig / Phase2Config the notebook uses, keeps one QwenVLMService
resident between jobs, builds a fresh YOLO detector per job (so BoT-SORT state never
leaks between videos), and calls `run_basira_notebook_pipeline`, the existing runner.
"""

from __future__ import annotations

import gc
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from app.core.config import BasiraConfig
from app.core.logging import get_logger
from app.core.vlm_config import Phase2Config
from app.services.detection_service import build_detection_service
from app.services.notebook_runner import BasiraNotebookResult, run_basira_notebook_pipeline
from app.services.video_upload import VideoValidationError
from app.services.vlm_service import QwenVLMService
from app.utils.class_mapping import load_configured_class_names
from app.workers.job_manager import Job, JobFailure

logger = get_logger("basira.api_pipeline")


def build_result_payload(res: BasiraNotebookResult, job: Job) -> Dict[str, Any]:
    """Converts the pipeline result into the JSON the frontend shows.

    Only fields produced by the pipeline are copied. VLM fields are included with
    their validation flags so the UI can avoid presenting unvalidated claims as fact.
    """
    p2 = res.phase2_result
    vlm = p2.vlm_analysis
    rec = p2.reconciliation
    m = res.metrics
    return {
        "job_id": job.job_id,
        "target_class": p2.target_class,
        "language": p2.language,
        "final_description": p2.final_description,
        "first_seen_sec": p2.first_seen_sec,
        "last_seen_sec": p2.last_seen_sec,
        "is_mock_inference": p2.is_mock_inference,
        "is_mock_vlm": p2.is_mock_vlm,
        "vlm": {
            "model_id": vlm.model_id,
            "is_valid_structured": vlm.is_valid_structured,
            "validation_errors": list(vlm.validation_errors),
            "validation_failure_stages": list(vlm.validation_failure_stages),
            "valid_chunk_count": vlm.valid_chunk_count,
            "total_chunk_count": vlm.total_chunk_count,
            "initial_visible_state": vlm.initial_visible_state,
            "important_interactions": vlm.important_interactions,
            "movement_summary": vlm.movement_summary,
            "pickup_or_placement_assessment": vlm.pickup_or_placement_assessment,
            "last_visible_state": vlm.last_visible_state,
            "uncertain_periods": vlm.uncertain_periods,
        },
        "temporal_events": [
            {
                "event_id": e.event_id,
                "event_type": e.event_type,
                "timestamp_sec": e.timestamp_sec,
                "confidence": e.confidence,
                "uncertainty": e.uncertainty,
                "event_status": e.event_status,
                "uncertainty_reason": e.uncertainty_reason,
                "track_id": e.track_id,
                "related_frames": list(e.related_frames),
            }
            for e in p2.temporal_events
        ],
        "reconciliation": (
            {
                "overall_certainty": rec.overall_certainty,
                "final_video_state": rec.final_video_state,
                "final_state_reason": rec.final_state_reason,
                "timeline_coverage_ratio": rec.timeline_coverage_ratio,
                "supported_event_ids": list(rec.supported_event_ids),
                "uncertain_event_ids": list(rec.uncertain_event_ids),
                "reconciled_summary_points": list(rec.reconciled_summary_points),
                "rejected_vlm_claims": list(rec.rejected_vlm_claims),
                "tracking_vs_visibility_notes": list(rec.tracking_vs_visibility_notes),
                "conflicts": [c.model_dump(mode="json") for c in rec.conflicts],
                "claim_audit": [c.model_dump(mode="json") for c in rec.claim_audit],
            }
            if rec is not None
            else None
        ),
        "evidence_claims": [c.model_dump(mode="json") for c in p2.evidence_claims],
        "warnings": list(p2.warnings),
        "diagnostics": {
            "total_execution_sec": m.get("total_execution_sec"),
            "phase1_yolo_tracking_sec": m.get("phase1_yolo_tracking_sec"),
            "phase2_vlm_understanding_sec": m.get("phase2_vlm_understanding_sec"),
            "processed_sampled_frames": m.get("processed_sampled_frames"),
            "selected_vlm_frames": m.get("selected_vlm_frames"),
            "total_target_detections": m.get("total_target_detections"),
            "unique_track_count": m.get("unique_track_count"),
            "temporal_events_count": m.get("temporal_events_count"),
            "detector_backend": m.get("detector_backend"),
            "tracker_backend": m.get("tracker_backend"),
            "vlm_model_id": m.get("vlm_model_id"),
            "gpu_device": m.get("gpu_device"),
            "peak_gpu_memory_mb": m.get("peak_gpu_memory_mb"),
        },
    }


class BasiraPipelineRunner:
    """Real pipeline runner used by the API on Kaggle."""

    def __init__(
        self,
        model_path: Path,
        dataset_yaml_path: Path,
        storage_dir: Path,
        max_video_size_mb: int,
        keep_vlm_loaded: bool = True,
        tracker_config_path: Optional[Path] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.dataset_yaml_path = Path(dataset_yaml_path)
        self.storage_dir = Path(storage_dir)
        self.max_video_size_mb = max_video_size_mb
        self.keep_vlm_loaded = keep_vlm_loaded
        self.tracker_config_path = tracker_config_path
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {
            "pipeline": "initializing",
            "detector": {"status": "not_checked"},
            "vlm": {"status": "not_loaded"},
            "error": None,
        }
        self._vlm: Optional[QwenVLMService] = None
        self._p2_cfg: Optional[Phase2Config] = None
        self._classes: Optional[Dict[int, str]] = None

    # -- config ----------------------------------------------------------
    def _p1_kwargs(self) -> Dict[str, Any]:
        kw: Dict[str, Any] = dict(
            model_path=self.model_path,
            dataset_yaml_path=self.dataset_yaml_path,
            storage_dir=self.storage_dir,
            allow_mock_fallback=False,
            tracker_type="botsort",
            max_video_size_mb=self.max_video_size_mb,
        )
        if self.tracker_config_path is not None:
            kw["tracker_config_path"] = self.tracker_config_path
        return kw

    def _build_p2_cfg(self) -> Phase2Config:
        vlm_side = None
        try:
            import torch

            if torch.cuda.is_available():
                total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                # Same rule as the validated Phase 6 notebook (cell 6).
                vlm_side = 448 if total_gb <= 16.5 else 768
        except Exception:
            pass
        kw: Dict[str, Any] = dict(
            allow_mock_vlm_fallback=False,
            vlm_quantization="4bit",
            sequential_gpu_offload=True,
            default_language="en",
        )
        if vlm_side is not None:
            kw["vlm_max_image_side"] = vlm_side
        return Phase2Config(**kw)

    # -- API used by the server -----------------------------------------
    def classes(self) -> Dict[int, str]:
        if self._classes is None:
            self._classes = load_configured_class_names(dataset_yaml_path=self.dataset_yaml_path)
        return self._classes

    def status(self) -> Dict[str, Any]:
        with self._lock:
            snap = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self._state.items()}
        try:
            import torch

            avail = bool(torch.cuda.is_available())
            snap["gpu"] = {
                "available": avail,
                "count": int(torch.cuda.device_count()) if avail else 0,
                "names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if avail
                else [],
            }
        except Exception:
            snap["gpu"] = {"available": False, "count": 0, "names": []}
        return snap

    def is_ready(self) -> bool:
        return self._state.get("pipeline") == "ready"

    def _set(self, **kw: Any) -> None:
        with self._lock:
            self._state.update(kw)

    def warmup(self) -> None:
        """Verifies YOLO weights/classes, then loads Qwen once. Never silently mocks."""
        try:
            self._set(pipeline="initializing", error=None)
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU not available; the real pipeline needs a GPU runtime.")
            self.classes()
            cfg = BasiraConfig(**self._p1_kwargs())
            cfg.ensure_directories()
            self._set(detector={"status": "loading"})
            det = build_detection_service(cfg)
            if det.is_mock:
                raise RuntimeError("Detector resolved to a mock; refusing to start.")
            names = dict(det.class_names)
            det.unload()  # a fresh detector is built per job
            self._set(detector={"status": "verified", "class_count": len(names), "backend": det.backend_name})

            self._p2_cfg = self._build_p2_cfg()
            self._set(vlm={"status": "loading", "model_id": self._p2_cfg.vlm_model_id})
            self._vlm = QwenVLMService(self._p2_cfg)
            self._vlm.load()
            self._set(
                vlm={"status": "loaded", "model_id": self._p2_cfg.vlm_model_id, "quantization": self._p2_cfg.vlm_quantization},
                pipeline="ready",
            )
            logger.info("Basira pipeline ready (YOLO verified, Qwen loaded).")
        except Exception as exc:
            logger.exception("Pipeline warmup failed")
            self._set(
                pipeline="failed",
                error=f"Model initialization failed ({type(exc).__name__}). See the backend log.",
            )

    def recover_after_error(self) -> None:
        """After a failed job, free CUDA cache; reload Qwen if the failure unloaded it."""
        try:
            if self._vlm is not None:
                self._vlm._cleanup_cuda_memory()
        except Exception:
            logger.warning("CUDA cleanup after error failed", exc_info=True)

    def shutdown(self) -> None:
        try:
            if self._vlm is not None:
                self._vlm.unload()
        except Exception:
            logger.warning("VLM unload at shutdown failed", exc_info=True)
        gc.collect()
        self._set(pipeline="stopped", vlm={"status": "unloaded"})

    # -- job execution ---------------------------------------------------
    def run(self, job: Job, progress: Callable[[str, str], None]) -> Dict[str, Any]:
        if not self.is_ready() or self._vlm is None or self._p2_cfg is None:
            raise JobFailure("backend_not_ready", "Models are not initialized. Try again shortly.")
        params = job.params
        out_dir = job.work_dir / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        p2_cfg = self._p2_cfg
        # Per-job knobs only change plain config fields; the resident Qwen service reads
        # them from this same config object, so they apply without a reload.
        p2_cfg.max_vlm_frames = int(params.get("max_vlm_frames", p2_cfg.max_vlm_frames))
        p2_cfg.default_language = params.get("language", "en")
        t0 = time.perf_counter()
        try:
            res = run_basira_notebook_pipeline(
                video_path=job.video_path,
                output_dir=out_dir,
                target_class=job.target_class,
                language=params.get("language", "en"),
                storage_dir=job.work_dir / "storage",
                model_path=self.model_path,
                dataset_yaml_path=self.dataset_yaml_path,
                tracker_config_path=self.tracker_config_path,
                sampling_fps=float(params.get("sampling_fps", 2.0)),
                conf_threshold=float(params.get("conf_threshold", 0.35)),
                max_vlm_frames=int(p2_cfg.max_vlm_frames),
                render_video=False,
                allow_mock_for_testing=False,
                vlm_service=self._vlm,
                phase2_config=p2_cfg,
                progress_callback=progress,
                keep_vlm_loaded=self.keep_vlm_loaded,
            )
        except VideoValidationError as exc:
            raise JobFailure("invalid_video", str(exc))
        payload = build_result_payload(res, job)
        payload["diagnostics"]["api_wall_clock_sec"] = round(time.perf_counter() - t0, 3)
        return payload
