"""Phase 1 Functional MVP Verification Suite.

Tests:
1. Dynamic class-name loading from `models/data.yaml` (no hardcoded COCO classes).
2. Video upload validation, safe path handling, and OpenCV metadata extraction.
3. Rejection of unsupported extensions and corrupted video files.
4. Streaming OpenCV frame sampling with preserved video timestamps.
5. MockDetectionService (test-only dependency) + multi-instance tracking + job-scoped IDs.
6. MemoryStore (SQLite WAL) & EventPipeline persistence with video timestamps.
7. End-to-end `run_phase1_mvp` execution on a synthetic MP4 sample video.
"""

from __future__ import annotations

import io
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
from app.services.detection_service import MockDetectionService, build_detection_service
from app.services.memory_store import ObjectMemoryService
from app.services.pipeline_mvp import run_phase1_mvp
from app.services.video_preprocessor import iter_sampled_frames
from app.services.video_upload import (
    VideoValidationError,
    sanitize_filename,
    validate_and_store_video_stream,
)
from app.utils.class_mapping import load_configured_class_names, resolve_target_class


def _create_synthetic_video(
    out_path: Path,
    width: int = 320,
    height: int = 240,
    fps: float = 10.0,
    duration_sec: float = 3.0,
) -> Path:
    """Generates a synthetic MP4 video with two moving bright objects on a dark background."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to open mp4v stream.")

    total_frames = int(round(fps * duration_sec))
    try:
        for i in range(total_frames):
            frame = np.full((height, width, 3), 18, dtype=np.uint8)
            # Object 1: moves left -> right in upper half
            x1 = 20 + i * 6
            cv2.rectangle(frame, (x1, 35), (x1 + 50, 85), (220, 220, 220), -1)
            # Object 2: moves right -> left in lower half
            x2 = max(20, 240 - i * 5)
            cv2.rectangle(frame, (x2, 145), (x2 + 55, 195), (200, 200, 200), -1)
            writer.write(frame)
    finally:
        writer.release()
    return out_path


def _make_test_config(tmp_dir: Path) -> BasiraConfig:
    return BasiraConfig(
        model_path=PROJECT_ROOT / "models" / "best.pt",
        dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
        tracker_config_path=PROJECT_ROOT / "configs" / "basira_botsort.yaml",
        storage_dir=tmp_dir / "storage",
        sampling_fps=2.0,
        allow_mock_fallback=True,
    )


def test_dynamic_class_loading_from_data_yaml() -> None:
    names = load_configured_class_names(dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml")
    assert len(names) == 20, f"Expected 20 Basira classes, got {len(names)}"
    cid, cname = resolve_target_class("mobile_phone", names)
    assert cid == 9 and cname == "Mobile Phone"
    cid2, cname2 = resolve_target_class("chairs", names)
    assert cid2 == 1 and cname2 == "Chair"

    try:
        resolve_target_class("giraffe_unknown", names)
        raise AssertionError("Expected ValueError for unknown class")
    except ValueError as exc:
        assert "Unknown target class" in str(exc)


def test_video_upload_validation_and_metadata() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p1_test_"))
    try:
        cfg = _make_test_config(tmp)
        cfg.ensure_directories()

        assert sanitize_filename("../../etc/passwd.mp4") == "passwd.mp4"

        # Unsupported extension
        try:
            validate_and_store_video_stream(
                io.BytesIO(b"not a video"), "evil.txt", "Chair", cfg
            )
            raise AssertionError("Expected VideoValidationError for .txt")
        except VideoValidationError:
            pass

        # Corrupted MP4 bytes
        try:
            validate_and_store_video_stream(
                io.BytesIO(b"corrupted_mp4_header_bytes"), "bad.mp4", "Chair", cfg
            )
            raise AssertionError("Expected VideoValidationError for corrupted mp4")
        except VideoValidationError:
            pass

        # Valid synthetic MP4
        vid_path = _create_synthetic_video(tmp / "sample.mp4", fps=10.0, duration_sec=3.0)
        with vid_path.open("rb") as f:
            rec = validate_and_store_video_stream(f, "sample.mp4", "Chair", cfg)

        assert rec.metadata.width == 320
        assert rec.metadata.height == 240
        assert abs(rec.metadata.fps - 10.0) < 0.1
        assert rec.metadata.frame_count == 30
        assert abs(rec.metadata.duration_sec - 3.0) < 0.2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_frame_sampling_and_timestamps() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p1_samp_"))
    try:
        vid_path = _create_synthetic_video(tmp / "sample.mp4", fps=10.0, duration_sec=3.0)
        frames = list(iter_sampled_frames(vid_path, sampling_fps=2.0))
        assert 5 <= len(frames) <= 7, f"Expected ~6 frames at 2 FPS over 3s, got {len(frames)}"
        timestamps = [f.timestamp_sec for f in frames]
        assert timestamps == sorted(timestamps), f"Timestamps not monotonic: {timestamps}"
        assert timestamps[0] == 0.0
        assert timestamps[-1] >= 2.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_end_to_end_phase1_mvp_with_mock_detector() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p1_e2e_"))
    try:
        cfg = _make_test_config(tmp)
        cfg.ensure_directories()
        vid_path = _create_synthetic_video(tmp / "moving_chairs.mp4", fps=10.0, duration_sec=3.0)

        mock_det = MockDetectionService(cfg)
        assert mock_det.is_mock is True

        res = run_phase1_mvp(
            video_path=vid_path,
            target_class="Chair",
            config=cfg,
            detector=mock_det,
            persist_memory=True,
        )

        assert res.is_mock_inference is True
        assert res.detector_backend == "mock_detector"
        assert res.target_class == "Chair"
        assert res.target_class_id == 1
        assert res.sampled_frame_count >= 5
        assert res.total_target_detections >= 10
        assert res.unique_track_count == 2, f"Expected 2 tracked objects, got {res.unique_track_count}"
        assert res.first_seen_sec == 0.0
        assert res.last_seen_sec is not None and res.last_seen_sec >= 2.0
        assert all(t.object_uid.startswith(f"{res.job_id}:") for t in res.tracks)
        assert len(res.events) >= 2

        # Verify SQLite WAL persistence
        mem = ObjectMemoryService(cfg)
        stats = mem.store.get_stats()
        objs = mem.store.list_objects(camera_id=res.job_id)
        evts = mem.store.list_events(camera_id=res.job_id)
        mem.close()

        assert stats["journal_mode"].lower() == "wal"
        assert len(objs) == 2
        assert len(evts) >= 2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_strict_yolo_requirement_when_mock_disabled() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p1_strict_"))
    try:
        cfg = _make_test_config(tmp)
        cfg.allow_mock_fallback = False
        try:
            build_detection_service(cfg)
            raise AssertionError("Expected FileNotFoundError/RuntimeError when best.pt/torch unavailable")
        except (FileNotFoundError, RuntimeError):
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    tests = [
        test_dynamic_class_loading_from_data_yaml,
        test_video_upload_validation_and_metadata,
        test_frame_sampling_and_timestamps,
        test_end_to_end_phase1_mvp_with_mock_detector,
        test_strict_yolo_requirement_when_mock_disabled,
    ]
    print("=" * 72)
    print("BASIRA VIDEO ENGINE - PHASE 1 MVP TEST SUITE")
    print("=" * 72)
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("=" * 72)
    print(f"ALL {len(tests)}/{len(tests)} PHASE 1 TESTS PASSED (MockDetectionService test mode)")
    print("=" * 72)
