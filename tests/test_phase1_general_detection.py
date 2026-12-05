"""Phase 1 General Detection & Target/Context Separation Verification Suite.

Tests (using MockDetectionService / synthetic frames in sandbox):
1. Target/context separation (target detections are not duplicated in context_candidates).
2. Multiple context classes preserved in one frame (Person, Table, Door, Chair).
3. Consistent confidence filtering across target and context detections.
4. Empty detections handling.
5. Unsupported target class handling.
6. Backward compatibility of existing target detection outputs (`candidates`, `tracks`, `total_target_detections`).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import BasiraConfig
from app.services.detection_service import MockDetectionService
from app.services.pipeline_mvp import run_phase1_mvp
from app.services.video_preprocessor import SampledFrame


def _create_synthetic_video(out_path: Path, fps: float = 10.0, duration_sec: float = 1.0) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (320, 240))
    try:
        for _ in range(int(round(fps * duration_sec))):
            writer.write(np.full((240, 320, 3), 25, dtype=np.uint8))
    finally:
        writer.release()
    return out_path


def _make_cfg(tmp_dir: Path) -> BasiraConfig:
    return BasiraConfig(
        model_path=PROJECT_ROOT / "models" / "best.pt",
        dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
        tracker_config_path=PROJECT_ROOT / "configs" / "basira_botsort.yaml",
        storage_dir=tmp_dir / "storage",
        sampling_fps=2.0,
        conf_threshold=0.35,
        allow_mock_fallback=True,
    )


def test_target_and_multiple_context_classes_separation() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_gdet_sep_"))
    try:
        cfg = _make_cfg(tmp)

        def multi_class_fn(sampled, target_id, target_name):
            return [
                {"class_id": 8, "confidence": 0.92, "bbox": [120, 60, 190, 110]},   # Laptop (target)
                {"class_id": 0, "confidence": 0.88, "bbox": [20, 20, 95, 220]},     # Person (context)
                {"class_id": 3, "confidence": 0.76, "bbox": [100, 105, 240, 210]},  # Table (context)
                {"class_id": 5, "confidence": 0.68, "bbox": [250, 15, 310, 225]},   # Door (context)
                {"class_id": 1, "confidence": 0.20, "bbox": [5, 130, 50, 210]},     # Chair below conf_threshold (filtered)
            ]

        det = MockDetectionService(cfg, custom_fn=multi_class_fn)
        target_id, target_name = det.resolve_target("Laptop")
        assert target_id == 8 and target_name == "Laptop"

        frame = SampledFrame(
            sampled_idx=0,
            raw_frame_idx=0,
            timestamp_sec=0.5,
            frame_bgr=np.zeros((240, 320, 3), dtype=np.uint8),
        )
        res = det.detect_frame(frame, target_id, target_name)

        assert len(res.candidates) == 1
        assert res.candidates[0]["class_id"] == 8
        assert res.candidates[0]["class_name"] == "Laptop"

        ctx_classes = {c["class_name"] for c in res.context_candidates}
        assert ctx_classes == {"Person", "Table", "Door"}
        assert "Laptop" not in ctx_classes, "Target must not be duplicated in context_candidates"
        assert "Chair" not in ctx_classes, "Low-confidence context detection must be filtered out"
        assert len(res.all_detections) == 4
        for item in res.all_detections:
            assert item["timestamp_sec"] == 0.5
            assert item["raw_frame_idx"] == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_empty_detections_and_unsupported_target_class() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_gdet_empty_"))
    try:
        cfg = _make_cfg(tmp)
        det = MockDetectionService(cfg, custom_fn=lambda _s, _tid, _tn: [])
        frame = SampledFrame(0, 0, 0.0, np.zeros((240, 320, 3), dtype=np.uint8))
        res = det.detect_frame(frame, 8, "Laptop")
        assert res.candidates == []
        assert res.context_candidates == []
        assert res.all_detections == []

        try:
            det.resolve_target("Wallet")
            raise AssertionError("Expected ValueError for unsupported class 'Wallet'")
        except ValueError as exc:
            assert "Unknown target class 'Wallet'" in str(exc)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_pipeline_mvp_preserves_target_and_context_detections() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_gdet_mvp_"))
    try:
        cfg = _make_cfg(tmp)
        cfg.ensure_directories()
        vid = _create_synthetic_video(tmp / "scene.mp4")

        def scene_fn(sampled, target_id, target_name):
            return [
                {"class_id": 8, "confidence": 0.90, "bbox": [120, 60, 190, 110]},
                {"class_id": 0, "confidence": 0.85, "bbox": [30, 30, 90, 210]},
                {"class_id": 3, "confidence": 0.72, "bbox": [100, 100, 230, 200]},
            ]

        det = MockDetectionService(cfg, custom_fn=scene_fn)
        p1_res = run_phase1_mvp(vid, "Laptop", cfg, detector=det, persist_memory=True)

        assert p1_res.target_class == "Laptop"
        assert p1_res.total_target_detections == p1_res.sampled_frame_count
        assert p1_res.unique_track_count == 1
        assert p1_res.total_context_detections == p1_res.sampled_frame_count * 2
        assert {d.class_name for d in p1_res.context_detections} == {"Person", "Table"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)




def test_confidence_threshold_boundaries_target_vs_context() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_gdet_thresh_"))
    try:
        cfg = _make_cfg(tmp)
        # Configured thresholds: track_low_thresh=0.12, conf_threshold=0.35 -> infer_conf=0.12
        assert cfg.track_low_thresh == 0.12
        assert cfg.conf_threshold == 0.35

        def boundary_fn(sampled, target_id, target_name):
            return [
                # Target (Laptop=8) across all 5 boundary cases
                {"class_id": 8, "confidence": 0.11, "bbox": [10, 10, 40, 40]},   # below track_low_thresh -> drop
                {"class_id": 8, "confidence": 0.12, "bbox": [50, 10, 80, 40]},   # == track_low_thresh -> keep target
                {"class_id": 8, "confidence": 0.25, "bbox": [90, 10, 120, 40]},  # between 0.12 & 0.35 -> keep target
                {"class_id": 8, "confidence": 0.35, "bbox": [130, 10, 160, 40]}, # == conf_floor -> keep target
                {"class_id": 8, "confidence": 0.60, "bbox": [170, 10, 200, 40]}, # above conf_floor -> keep target
                # Context (Person=0, Table=3, Door=5, Chair=1, Book=17) across all 5 boundary cases
                {"class_id": 0, "confidence": 0.11, "bbox": [10, 60, 40, 120]},  # < 0.12 -> drop
                {"class_id": 3, "confidence": 0.12, "bbox": [50, 60, 80, 120]},  # == 0.12 -> drop context
                {"class_id": 5, "confidence": 0.25, "bbox": [90, 60, 120, 120]}, # < 0.35 -> drop context
                {"class_id": 1, "confidence": 0.35, "bbox": [130, 60, 160, 120]},# == 0.35 -> keep context
                {"class_id": 17, "confidence": 0.60, "bbox": [170, 60, 200, 120]},# > 0.35 -> keep context
            ]

        det = MockDetectionService(cfg, custom_fn=boundary_fn)
        frame = SampledFrame(0, 0, 0.0, np.zeros((240, 320, 3), dtype=np.uint8))
        res = det.detect_frame(frame, 8, "Laptop")

        target_confs = sorted(c["confidence"] for c in res.candidates)
        assert target_confs == [0.12, 0.25, 0.35, 0.60], f"Unexpected target confs: {target_confs}"

        ctx_confs = sorted((c["class_name"], c["confidence"]) for c in res.context_candidates)
        assert ctx_confs == [("Book", 0.60), ("Chair", 0.35)], f"Unexpected context confs: {ctx_confs}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_all() -> None:
    tests = [
        test_target_and_multiple_context_classes_separation,
        test_empty_detections_and_unsupported_target_class,
        test_pipeline_mvp_preserves_target_and_context_detections,
        test_confidence_threshold_boundaries_target_vs_context,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} Phase 1 general detection tests passed (MockDetectionService).")


if __name__ == "__main__":
    run_all()
