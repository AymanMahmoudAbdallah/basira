"""Phase 6 Real GPU Validation Script for Basira Video Understanding Engine.

Executes the full approved Basira pipeline (Phases 1-5) on real CUDA hardware
with strict non-mock enforcement:
    ALLOW_MOCK_FALLBACK=false
    ALLOW_MOCK_VLM_FALLBACK=false

Example:
    python3 scripts/validate_real_gpu.py \
        --video /kaggle/input/basira-videos/sample2.mp4 \
        --target-class Laptop \
        --model-path /kaggle/input/basira-weights/best.pt \
        --data-yaml models/data.yaml \
        --language en \
        --output-dir /kaggle/working/phase6_artifacts
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase6_preflight import collect_environment_inventory

HISTORICAL_BASELINE_SAMPLE2 = {
    "video": "sample2.mp4",
    "resolution": "1920x1080",
    "duration_sec": 17.1635,
    "fps": 29.8307,
    "frame_count": 512,
    "execution_time_sec": 69.302,
    "target_detections": 13,
    "unique_tracks": 1,
    "temporal_events": 3,
    "selected_vlm_frames": 16,
    "known_failure": (
        "Old description implied an exact disappearance time around 13.53s "
        "when last confirmed observation was ~5.53s."
    ),
}


def _gpu_mem_snapshot(torch_mod: Any) -> Dict[str, Any]:
    if not torch_mod.cuda.is_available():
        return {"device_count": 0, "devices": {}}
    devices: Dict[str, Any] = {}
    for idx in range(torch_mod.cuda.device_count()):
        torch_mod.cuda.synchronize(idx)
        free_b, total_b = torch_mod.cuda.mem_get_info(idx)
        devices[f"cuda:{idx}"] = {
            "name": torch_mod.cuda.get_device_name(idx),
            "allocated_mb": round(torch_mod.cuda.memory_allocated(idx) / (1024 ** 2), 2),
            "reserved_mb": round(torch_mod.cuda.memory_reserved(idx) / (1024 ** 2), 2),
            "peak_allocated_mb": round(torch_mod.cuda.max_memory_allocated(idx) / (1024 ** 2), 2),
            "peak_reserved_mb": round(torch_mod.cuda.max_memory_reserved(idx) / (1024 ** 2), 2),
            "free_mb": round(free_b / (1024 ** 2), 2),
            "total_mb": round(total_b / (1024 ** 2), 2),
        }
    return {"device_count": torch_mod.cuda.device_count(), "devices": devices}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("basira.phase6_validation")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def main() -> int:
    default_out = "/kaggle/working/phase6_artifacts" if Path("/kaggle/working").exists() else str(PROJECT_ROOT / "phase6_artifacts")
    parser = argparse.ArgumentParser(description="Basira Phase 6 Real GPU Validation (Phases 1-5 End-to-End)")
    parser.add_argument("--video", type=str, required=True, help="Path to real sample video (e.g. sample2.mp4)")
    parser.add_argument("--target-class", type=str, default="Laptop", help="Target class from data.yaml")
    parser.add_argument("--model-path", type=str, default=os.environ.get("MODEL_PATH", "models/best.pt"), help="Path to YOLO best.pt")
    parser.add_argument("--data-yaml", type=str, default=os.environ.get("DATASET_YAML_PATH", "models/data.yaml"), help="Path to data.yaml")
    parser.add_argument("--language", type=str, default="en", choices=["en", "ar"], help="Output description language")
    parser.add_argument("--output-dir", type=str, default=default_out, help="Directory for phase6_artifacts outputs")
    parser.add_argument("--warm-check", action="store_true", help="Run a second warm Phase 1 pass to measure warm vs cold latency")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(out_dir / "phase6_execution.log")

    # Enforce strict non-mock real-GPU configuration
    os.environ["MODEL_PATH"] = args.model_path
    os.environ["DATASET_YAML_PATH"] = args.data_yaml
    os.environ["ALLOW_MOCK_FALLBACK"] = "false"
    os.environ["ALLOW_MOCK_VLM_FALLBACK"] = "false"
    os.environ["TRACKER_TYPE"] = "botsort"
    os.environ["VLM_QUANTIZATION"] = "4bit"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    timings: Dict[str, float] = {}
    gpu_metrics: Dict[str, Any] = {}
    stage_errors: List[Dict[str, str]] = []
    total_t0 = time.perf_counter()

    # Stage 1: Environment & Dependency Validation
    env_info = collect_environment_inventory()
    _write_json(out_dir / "environment.json", env_info)
    logger.info("Environment inventory saved to %s", out_dir / "environment.json")

    video_path = Path(args.video).expanduser().resolve()
    model_path = Path(args.model_path).expanduser().resolve()
    data_yaml_path = Path(args.data_yaml).expanduser().resolve()

    if not video_path.is_file():
        msg = f"Video file not found: {video_path}"
        logger.error(msg)
        stage_errors.append({"stage": "input_validation", "error": msg})
        _write_json(out_dir / "performance_metrics.json", {"timings_sec": timings, "gpu": gpu_metrics, "errors": stage_errors})
        return 1

    if not model_path.is_file():
        msg = f"YOLO checkpoint not found: {model_path}"
        logger.error(msg)
        stage_errors.append({"stage": "input_validation", "error": msg})
        _write_json(out_dir / "performance_metrics.json", {"timings_sec": timings, "gpu": gpu_metrics, "errors": stage_errors})
        return 1

    if not data_yaml_path.is_file():
        msg = f"data.yaml not found: {data_yaml_path}"
        logger.error(msg)
        stage_errors.append({"stage": "input_validation", "error": msg})
        _write_json(out_dir / "performance_metrics.json", {"timings_sec": timings, "gpu": gpu_metrics, "errors": stage_errors})
        return 1

    try:
        import torch  # type: ignore
        import ultralytics  # type: ignore
        import transformers  # type: ignore
        import accelerate  # type: ignore
        import bitsandbytes  # type: ignore
    except ImportError as exc:
        msg = f"Missing required GPU/VLM dependency: {exc}"
        logger.error(msg)
        stage_errors.append({"stage": "dependency_check", "error": msg})
        _write_json(out_dir / "performance_metrics.json", {"timings_sec": timings, "gpu": gpu_metrics, "errors": stage_errors})
        return 1

    if not torch.cuda.is_available():
        msg = "CUDA GPU is NOT available. Real GPU validation requires CUDA."
        logger.error(msg)
        stage_errors.append({"stage": "cuda_check", "error": msg})
        _write_json(out_dir / "performance_metrics.json", {"timings_sec": timings, "gpu": gpu_metrics, "errors": stage_errors})
        return 1

    from app.core.config import BasiraConfig
    from app.core.vlm_config import Phase2Config
    from app.services.clip_selector import ClipSelector
    from app.services.description_generator import DescriptionGenerator
    from app.services.detection_service import YOLODetectionService
    from app.services.event_extractor import TemporalEventExtractor
    from app.services.evidence_reconciler import EvidenceReconciler
    from app.services.pipeline_mvp import run_phase1_mvp
    from app.services.pipeline_understanding import _build_context_summary
    from app.services.vlm_service import QwenVLMService, prepare_image_payloads
    from app.utils.class_mapping import load_configured_class_names

    tmp_dir: Optional[Path] = None
    try:
        tmp_dir = Path(tempfile.mkdtemp(prefix="basira_phase6_"))
        p1_cfg = BasiraConfig(
            model_path=model_path,
            dataset_yaml_path=data_yaml_path,
            storage_dir=tmp_dir / "storage",
            allow_mock_fallback=False,
            tracker_type="botsort",
        )
        p1_cfg.ensure_directories()
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        default_side = 448 if total_vram_gb <= 16.5 else 768
        vlm_side = int(os.environ.get("VLM_MAX_IMAGE_SIDE", default_side))
        p2_cfg = Phase2Config(
            allow_mock_vlm_fallback=False,
            vlm_quantization="4bit",
            vlm_max_image_side=vlm_side,
            sequential_gpu_offload=True,
            default_language=args.language,
        )

        # Stage 2: Model Inventory & Class Agreement
        yaml_classes = load_configured_class_names(dataset_yaml_path=data_yaml_path)
        for _i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(_i)
        t_yolo_load = time.perf_counter()
        detector = YOLODetectionService(p1_cfg)
        timings["yolo_model_load_sec"] = round(time.perf_counter() - t_yolo_load, 4)

        if detector.is_mock or detector.backend_name != "yolo11":
            raise RuntimeError(f"Expected real yolo11 detector, got backend={detector.backend_name}, is_mock={detector.is_mock}")

        ckpt_classes = {int(k): str(v) for k, v in detector.class_names.items()}
        yaml_classes_norm = {int(k): str(v) for k, v in yaml_classes.items()}
        class_match = ckpt_classes == yaml_classes_norm
        model_inventory = {
            "model_path": str(model_path),
            "model_size_bytes": model_path.stat().st_size,
            "data_yaml_path": str(data_yaml_path),
            "expected_class_count": 20,
            "yaml_class_count": len(yaml_classes_norm),
            "checkpoint_class_count": len(ckpt_classes),
            "exact_class_agreement": class_match,
            "checkpoint_classes": {str(k): v for k, v in ckpt_classes.items()},
            "vlm_model_id": p2_cfg.vlm_model_id,
            "vlm_quantization": p2_cfg.vlm_quantization,
            "tracker_type": p1_cfg.tracker_type,
            "allow_mock_fallback": p1_cfg.allow_mock_fallback,
            "allow_mock_vlm_fallback": p2_cfg.allow_mock_vlm_fallback,
        }
        _write_json(out_dir / "model_inventory.json", model_inventory)
        if not class_match or len(ckpt_classes) != 20:
            raise RuntimeError("Checkpoint class names do not match the expected 20 classes in models/data.yaml.")
        logger.info("YOLO11 loaded in %.3fs; 20-class agreement verified.", timings["yolo_model_load_sec"])

        # Stage 3: Phase 1 Real Pipeline (Detection + Target BoT-SORT + Context Tracking + Relationships)
        t_p1 = time.perf_counter()
        try:
            p1_result = run_phase1_mvp(
                video_path=video_path,
                target_class=args.target_class,
                config=p1_cfg,
                detector=detector,
                persist_memory=True,
            )
        finally:
            gpu_metrics["after_phase1_before_yolo_unload"] = _gpu_mem_snapshot(torch)
            detector.unload()
            gpu_metrics["after_yolo_unload"] = _gpu_mem_snapshot(torch)

        timings["phase1_cold_pipeline_sec"] = round(time.perf_counter() - t_p1, 4)

        if args.warm_check:
            t_warm = time.perf_counter()
            warm_det = YOLODetectionService(p1_cfg)
            try:
                _ = run_phase1_mvp(
                    video_path=video_path,
                    target_class=args.target_class,
                    config=p1_cfg,
                    detector=warm_det,
                    persist_memory=False,
                )
            finally:
                warm_det.unload()
            timings["phase1_warm_pipeline_sec"] = round(time.perf_counter() - t_warm, 4)

        _write_json(out_dir / "video_metadata.json", p1_result.video_metadata.dict())
        _write_json(
            out_dir / "detection_results.json",
            {
                "target_class": p1_result.target_class,
                "target_class_id": p1_result.target_class_id,
                "detector_backend": p1_result.detector_backend,
                "is_mock_inference": p1_result.is_mock_inference,
                "sampled_frame_count": p1_result.sampled_frame_count,
                "total_target_detections": p1_result.total_target_detections,
                "total_context_detections": p1_result.total_context_detections,
                "context_detections": [d.dict() for d in p1_result.context_detections],
            },
        )
        _write_json(
            out_dir / "tracking_results.json",
            {
                "tracker_backend": p1_result.tracker_backend,
                "unique_track_count": p1_result.unique_track_count,
                "first_seen_sec": p1_result.first_seen_sec,
                "last_seen_sec": p1_result.last_seen_sec,
                "tracks": [t.dict() for t in p1_result.tracks],
                "mvp_events": [e.dict() for e in p1_result.events],
            },
        )
        _write_json(
            out_dir / "context_tracking_results.json",
            {
                "unique_context_track_count": p1_result.unique_context_track_count,
                "context_tracks": [t.dict() for t in p1_result.context_tracks],
            },
        )
        _write_json(
            out_dir / "relationship_results.json",
            {
                "spatial_relationships_count": len(p1_result.spatial_relationships),
                "temporal_relationships_count": len(p1_result.temporal_relationships),
                "spatial_relationships": [r.dict() for r in p1_result.spatial_relationships],
                "temporal_relationships": [r.dict() for r in p1_result.temporal_relationships],
            },
        )
        logger.info(
            "Phase 1 complete in %.3fs: target_dets=%d, target_tracks=%d, context_dets=%d, context_tracks=%d",
            timings["phase1_cold_pipeline_sec"],
            p1_result.total_target_detections,
            p1_result.unique_track_count,
            p1_result.total_context_detections,
            p1_result.unique_context_track_count,
        )

        # Stage 4: Phase 3 Temporal Event Extraction
        t_evt = time.perf_counter()
        extractor = TemporalEventExtractor(p2_cfg)
        temporal_events = extractor.extract(p1_result)
        timings["event_extraction_sec"] = round(time.perf_counter() - t_evt, 4)
        _write_json(out_dir / "temporal_events.json", [e.dict() for e in temporal_events])
        logger.info("Extracted %d temporal events in %.3fs.", len(temporal_events), timings["event_extraction_sec"])

        # Stage 5: Phase 4 Event-Adaptive Clip Selection
        t_clip = time.perf_counter()
        selector = ClipSelector(p2_cfg)
        segments = selector.plan_segments(temporal_events, p1_result.video_metadata)
        segments, sampled_frames = selector.extract_frames_for_segments(
            video_path=video_path,
            segments=segments,
            video_metadata=p1_result.video_metadata,
        )
        timings["clip_selection_sec"] = round(time.perf_counter() - t_clip, 4)
        _write_json(
            out_dir / "selected_frames.json",
            {
                "segments": [s.dict() for s in segments],
                "frames": [
                    {
                        **f.meta.dict(),
                        "frame_shape": list(f.frame_bgr.shape),
                    }
                    for f in sampled_frames
                ],
            },
        )
        logger.info("Selected %d VLM frames across %d segments in %.3fs.", len(sampled_frames), len(segments), timings["clip_selection_sec"])

        # Stage 6: Qwen Image Payload Preparation
        t_prep = time.perf_counter()
        pil_images, payload_metadata = prepare_image_payloads(sampled_frames, max_side=p2_cfg.vlm_max_image_side)
        timings["qwen_preprocessing_sec"] = round(time.perf_counter() - t_prep, 4)
        _write_json(
            out_dir / "vlm_payload_metadata.json",
            {"image_count": len(pil_images), "payload_metadata": payload_metadata},
        )

        # Stage 7: Real Qwen2.5-VL-7B-Instruct Inference
        for _i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(_i)
        vlm = QwenVLMService(p2_cfg)
        t_qload = time.perf_counter()
        vlm.load()
        timings["qwen_model_load_sec"] = round(time.perf_counter() - t_qload, 4)
        gpu_metrics["after_qwen_load"] = _gpu_mem_snapshot(torch)
        gpu_metrics["qwen_device_map"] = vlm.get_device_map_summary()

        context_summary = _build_context_summary(p1_result)
        t_qgen = time.perf_counter()
        try:
            analyze_params = inspect.signature(vlm.analyze_segments).parameters
            if "context_summary" in analyze_params:
                vlm_analysis = vlm.analyze_segments(
                    target_class=p1_result.target_class,
                    temporal_events=temporal_events,
                    segments=segments,
                    frames=sampled_frames,
                    context_summary=context_summary,
                )
            else:
                vlm_analysis = vlm.analyze_segments(
                    target_class=p1_result.target_class,
                    temporal_events=temporal_events,
                    segments=segments,
                    frames=sampled_frames,
                )
            timings["qwen_generation_sec"] = round(time.perf_counter() - t_qgen, 4)
            gpu_metrics["after_qwen_inference"] = _gpu_mem_snapshot(torch)
            gpu_metrics["qwen_run_stats"] = vlm.last_run_stats
        finally:
            vlm.unload()
            gpu_metrics["after_qwen_unload"] = _gpu_mem_snapshot(torch)

        _write_json(out_dir / "qwen_structured_output.json", vlm_analysis.dict())
        logger.info("Qwen2.5-VL inference completed in %.3fs.", timings["qwen_generation_sec"])

        # Stage 8: Evidence Reconciliation & Final Description
        t_rec = time.perf_counter()
        reconciler = EvidenceReconciler()
        reconciliation = reconciler.reconcile(
            phase1_result=p1_result,
            temporal_events=temporal_events,
            segments=segments,
            vlm_result=vlm_analysis,
        )
        timings["evidence_reconciliation_sec"] = round(time.perf_counter() - t_rec, 4)
        _write_json(out_dir / "reconciliation_report.json", reconciliation.dict())

        t_desc = time.perf_counter()
        generator = DescriptionGenerator()
        final_paragraph, claims = generator.generate(
            phase1_result=p1_result,
            temporal_events=temporal_events,
            vlm_result=vlm_analysis,
            language=args.language,
            reconciliation=reconciliation,
        )
        timings["description_generation_sec"] = round(time.perf_counter() - t_desc, 4)
        _write_json(
            out_dir / "final_description.json",
            {
                "language": args.language,
                "target_class": p1_result.target_class,
                "final_description": final_paragraph,
                "evidence_claims": [c.dict() for c in claims],
            },
        )

        timings["total_execution_sec"] = round(time.perf_counter() - total_t0, 4)
        _write_json(
            out_dir / "performance_metrics.json",
            {
                "timings_sec": timings,
                "gpu": gpu_metrics,
                "errors": stage_errors,
            },
        )

        regression = {
            "historical_baseline": HISTORICAL_BASELINE_SAMPLE2,
            "current_real_run": {
                "video_metadata": p1_result.video_metadata.dict(),
                "total_execution_sec": timings["total_execution_sec"],
                "total_target_detections": p1_result.total_target_detections,
                "unique_target_tracks": p1_result.unique_track_count,
                "total_context_detections": p1_result.total_context_detections,
                "unique_context_tracks": p1_result.unique_context_track_count,
                "temporal_events_count": len(temporal_events),
                "selected_vlm_frames": len(sampled_frames),
                "first_seen_sec": p1_result.first_seen_sec,
                "last_seen_sec": p1_result.last_seen_sec,
                "final_description": final_paragraph,
            },
        }
        _write_json(out_dir / "regression_comparison.json", regression)
        logger.info("Phase 6 Real GPU Validation completed in %.3fs.", timings["total_execution_sec"])
        return 0

    except Exception as exc:
        logger.exception("Phase 6 Real GPU Validation failed: %s", exc)
        stage_errors.append({"stage": "execution", "error": f"{type(exc).__name__}: {exc}"})
        timings["total_execution_sec"] = round(time.perf_counter() - total_t0, 4)
        _write_json(
            out_dir / "performance_metrics.json",
            {"timings_sec": timings, "gpu": gpu_metrics, "errors": stage_errors},
        )
        return 1
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
