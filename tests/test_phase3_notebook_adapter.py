"""Phase 3.1 Notebook Adapter, Serialization & Annotated Video Verification Suite.

Tests (using synthetic MP4 + MockDetectionService / MockVLMService in sandbox):
1. Adapter input validation (missing video file).
2. Adapter result handling (`BasiraNotebookResult`) and complete `outputs/` directory.
3. Correct Phase 1 -> unload YOLO -> Phase 2 -> unload Qwen invocation order.
4. Prevention of duplicate detection execution (`detect_frame` called once per sampled frame).
5. Strict mock rejection (`allow_mock_for_testing=False`).
6. JSON serialization (`detections.json`, `tracking_results.json`, `events.json`, `vlm_analysis.json`, `metrics.json`).
7. English & Arabic `final_description.txt` export.
8. Selected-frame export (`selected_clips/*.jpg` + `manifest.json`).
9. Annotated video rendering (`annotated_video.mp4` readable by OpenCV).
10. Error handling & GPU cleanup on exception + `execution.log` creation.
11. Structural validation of `Basira_Full_Pipeline.ipynb`.
"""

from __future__ import annotations

import json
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
from app.core.vlm_config import Phase2Config
from app.services.detection_service import MockDetectionService
from app.services.notebook_runner import run_basira_notebook_pipeline
from app.services.video_upload import VideoValidationError
from app.services.vlm_service import MockVLMService


def _create_synthetic_video(
    out_path: Path,
    width: int = 320,
    height: int = 240,
    fps: float = 10.0,
    duration_sec: float = 3.0,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to open mp4v stream.")
    try:
        for i in range(int(round(fps * duration_sec))):
            frame = np.full((height, width, 3), 22, dtype=np.uint8)
            x1 = 20 + i * 6
            cv2.rectangle(frame, (x1, 50), (x1 + 50, 100), (225, 225, 225), -1)
            writer.write(frame)
    finally:
        writer.release()
    return out_path


def test_adapter_input_validation_and_strict_mock_rejection() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p3_val_"))
    try:
        try:
            run_basira_notebook_pipeline(
                video_path=tmp / "nonexistent.mp4",
                output_dir=tmp / "outputs",
                storage_dir=tmp / "storage",
            )
            raise AssertionError("Expected VideoValidationError for missing video")
        except VideoValidationError:
            pass

        vid = _create_synthetic_video(tmp / "strict.mp4")
        try:
            run_basira_notebook_pipeline(
                video_path=vid,
                output_dir=tmp / "outputs",
                storage_dir=tmp / "storage",
                model_path=PROJECT_ROOT / "models" / "best.pt",
                dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
                tracker_config_path=PROJECT_ROOT / "configs" / "basira_botsort.yaml",
                allow_mock_for_testing=False,
            )
            raise AssertionError("Expected failure when strict mode is enabled without real weights/GPU")
        except (FileNotFoundError, RuntimeError):
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_adapter_end_to_end_outputs_order_and_no_duplicate_detection() -> None:
    call_log = []

    class CountingSpyDetector(MockDetectionService):
        def __init__(self, cfg: BasiraConfig) -> None:
            super().__init__(cfg)
            self.detect_calls = 0

        def detect_frame(self, *args, **kwargs):
            self.detect_calls += 1
            return super().detect_frame(*args, **kwargs)

        def unload(self) -> None:
            call_log.append("detector_unload")

    class SpyVLM(MockVLMService):
        def load(self) -> None:
            call_log.append("vlm_load")

        def analyze_segments(self, *args, **kwargs):
            call_log.append("vlm_analyze")
            return super().analyze_segments(*args, **kwargs)

        def unload(self) -> None:
            call_log.append("vlm_unload")

    tmp = Path(tempfile.mkdtemp(prefix="basira_p3_e2e_"))
    try:
        vid = _create_synthetic_video(tmp / "sample.mp4", fps=10.0, duration_sec=3.0)
        p1_cfg = BasiraConfig(
            model_path=PROJECT_ROOT / "models" / "best.pt",
            dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
            tracker_config_path=PROJECT_ROOT / "configs" / "basira_botsort.yaml",
            storage_dir=tmp / "storage",
            sampling_fps=2.0,
            allow_mock_fallback=True,
        )
        p2_cfg = Phase2Config(allow_mock_vlm_fallback=True, sequential_gpu_offload=True)
        spy_det = CountingSpyDetector(p1_cfg)
        spy_vlm = SpyVLM(p2_cfg)

        out_dir = tmp / "outputs"
        res = run_basira_notebook_pipeline(
            video_path=vid,
            output_dir=out_dir,
            target_class="Mobile Phone",
            language="en",
            storage_dir=tmp / "storage",
            model_path=PROJECT_ROOT / "models" / "best.pt",
            dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
            tracker_config_path=PROJECT_ROOT / "configs" / "basira_botsort.yaml",
            sampling_fps=2.0,
            allow_mock_for_testing=True,
            detector=spy_det,
            vlm_service=spy_vlm,
        )

        # 1. Verify no duplicate detection execution
        assert spy_det.detect_calls == res.phase1_result.sampled_frame_count
        # 2. Verify sequential GPU order: detector unloaded BEFORE VLM loads
        assert call_log == ["detector_unload", "vlm_load", "vlm_analyze", "vlm_unload"]

        # 3. Verify all required files exist
        expected_files = [
            "annotated_video.mp4",
            "detections.json",
            "tracking_results.json",
            "events.json",
            "vlm_analysis.json",
            "final_description.txt",
            "metrics.json",
            "execution.log",
        ]
        for fname in expected_files:
            assert (out_dir / fname).exists(), f"Missing exported file: {fname}"

        # 4. Verify selected_clips/ export
        manifest = json.loads((out_dir / "selected_clips" / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["saved_frame_count"] >= 1
        for item in manifest["frames"]:
            assert Path(item["path"]).exists()

        # 5. Verify annotated_video.mp4 is readable by OpenCV
        cap = cv2.VideoCapture(str(out_dir / "annotated_video.mp4"))
        assert cap.isOpened()
        ok, frame = cap.read()
        cap.release()
        assert ok and frame is not None and frame.shape[:2] == (240, 320)

        # 6. Verify Arabic export
        out_ar = tmp / "outputs_ar"
        res_ar = run_basira_notebook_pipeline(
            video_path=vid,
            output_dir=out_ar,
            target_class="Mobile Phone",
            language="ar",
            storage_dir=tmp / "storage",
            model_path=PROJECT_ROOT / "models" / "best.pt",
            dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
            tracker_config_path=PROJECT_ROOT / "configs" / "basira_botsort.yaml",
            allow_mock_for_testing=True,
            detector=MockDetectionService(p1_cfg),
            vlm_service=MockVLMService(p2_cfg),
        )
        ar_txt = (out_ar / "final_description.txt").read_text(encoding="utf-8")
        assert res_ar.phase2_result.language == "ar"
        assert "ظهر الكائن" in ar_txt
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_adapter_error_cleanup_and_execution_log() -> None:
    class FailingVLM(MockVLMService):
        def __init__(self, cfg: Phase2Config) -> None:
            super().__init__(cfg)
            self.unloaded = False

        def analyze_segments(self, *args, **kwargs):
            raise RuntimeError("Simulated VLM failure")

        def unload(self) -> None:
            self.unloaded = True

    tmp = Path(tempfile.mkdtemp(prefix="basira_p3_err_"))
    try:
        vid = _create_synthetic_video(tmp / "err.mp4")
        p1_cfg = BasiraConfig(
            model_path=PROJECT_ROOT / "models" / "best.pt",
            dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
            tracker_config_path=PROJECT_ROOT / "configs" / "basira_botsort.yaml",
            storage_dir=tmp / "storage",
            allow_mock_fallback=True,
        )
        p2_cfg = Phase2Config(allow_mock_vlm_fallback=True, sequential_gpu_offload=True)
        failing_vlm = FailingVLM(p2_cfg)
        out_dir = tmp / "outputs"

        try:
            run_basira_notebook_pipeline(
                video_path=vid,
                output_dir=out_dir,
                storage_dir=tmp / "storage",
                model_path=PROJECT_ROOT / "models" / "best.pt",
                dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
                tracker_config_path=PROJECT_ROOT / "configs" / "basira_botsort.yaml",
                allow_mock_for_testing=True,
                detector=MockDetectionService(p1_cfg),
                vlm_service=failing_vlm,
            )
            raise AssertionError("Expected RuntimeError from FailingVLM")
        except RuntimeError as exc:
            assert "Simulated VLM failure" in str(exc)

        assert failing_vlm.unloaded is True
        assert (out_dir / "execution.log").exists()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_notebook_structure_valid_and_strict() -> None:
    nb_path = PROJECT_ROOT / "Basira_Full_Pipeline.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 16
    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "run_basira_notebook_pipeline" in all_src
    assert "allow_mock_for_testing=False" in all_src
    assert "ALLOW_MOCK_FALLBACK'] = 'false'" in all_src
    assert "ALLOW_MOCK_VLM_FALLBACK'] = 'false'" in all_src


def run_all() -> None:
    tests = [
        test_adapter_input_validation_and_strict_mock_rejection,
        test_adapter_end_to_end_outputs_order_and_no_duplicate_detection,
        test_adapter_error_cleanup_and_execution_log,
        test_notebook_structure_valid_and_strict,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} Phase 3.1 notebook adapter tests passed (mock/fallback mode).")


if __name__ == "__main__":
    run_all()
