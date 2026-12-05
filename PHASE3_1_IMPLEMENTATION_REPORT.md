# Phase 3.1 — Basira Kaggle Runtime Integration & Implementation Report

**Date:** 2026-12-04  
**Repository:** `basira_video_engine/`

---

## 1. Files Created & Modified

### New Files Created
- `Basira_Full_Pipeline.ipynb`: 16-cell executable Kaggle Notebook covering environment inspection, dependency validation, asset path configuration, strict non-mock initialization, lightweight model/class checks, video preview, pipeline execution, visual inspection, and ZIP export.
- `app/services/notebook_runner.py`: Thin notebook integration adapter (`run_basira_notebook_pipeline()`, `BasiraNotebookResult`).
- `app/services/result_serializer.py`: Output serialization utilities (`serialize_pipeline_outputs()`, `export_selected_frames()`).
- `app/services/video_annotator.py`: Annotated MP4 renderer (`render_annotated_video()`).
- `requirements-kaggle.txt`: Minimal Kaggle-specific dependency specification avoiding blind PyTorch/CUDA reinstallation.
- `tests/test_phase3_notebook_adapter.py`: Verification suite for the adapter, serializers, annotator, error cleanup, and `.ipynb` structure.
- `PHASE3_1_IMPLEMENTATION_REPORT.md`: This report.

### Existing Files Modified
- **None.** All existing Phase 1 and Phase 2 modules, configs, and tests remain untouched and backward-compatible.

---

## 2. Integration Architecture & Adapter Signature

The notebook invokes a single synchronous Python adapter (`app/services/notebook_runner.py`) with no FastAPI or background worker dependency:

```python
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
) -> BasiraNotebookResult
```

### Model Lifecycle & No-Duplicate Execution
1. **Phase 1:** Instantiates `det = build_detection_service(p1_cfg)` (`allow_mock_fallback=False` by default) and runs `run_phase1_mvp(..., detector=det)` inside `try...finally` so `det.unload()` is always called before Phase 2.
2. **Annotation:** Renders `output_dir/annotated_video.mp4` on CPU from `Phase1TrackingResult.tracks`.
3. **Phase 2:** Calls `run_phase2_understanding(..., phase1_result=p1_res)` so Phase 1 detection/tracking is **never** executed twice, and `QwenVLMService` loads in 4-bit only after YOLO is unloaded, then unloads in `try...finally`.

---

## 3. Output Serialization & Annotated Video Behavior

All artifacts are written to `output_dir` (e.g. `/kaggle/working/basira_runtime/outputs/`):
- `annotated_video.mp4`: Rendered via OpenCV from `Phase1TrackingResult.tracks` (`bbox_history`, `timestamps_sec`, `confidences`, `track_id`, `class_name`) with timestamp overlay. Preserves input FPS and dimensions.
- `detections.json`: Serializes confirmed tracked target observations from `Phase1TrackingResult.tracks` (explicitly noting `source="Phase1TrackingResult.tracks"`, as raw untracked per-frame `FrameDetections` are not retained by `Phase1TrackingResult`).
- `tracking_results.json`: Serializes `TrackTrajectory` records, `object_uid`s, `tracker_backend`, and `video_metadata`.
- `events.json`: Serializes Phase 2 `temporal_events` (preserving `uncertainty="observed"|"uncertain"`) and `phase1_lifecycle_events`.
- `selected_clips/`: Saves the exact `frame_idx` frames selected by `ClipSelector` as `frame_<idx>_t<ts>s.jpg` plus `manifest.json`.
- `vlm_analysis.json`: Serializes `VLMAnalysisResult`, `selected_segments`, `evidence_claims`, and `warnings`.
- `final_description.txt`: UTF-8 chronological paragraph in English (`en`) or Arabic (`ar`).
- `metrics.json`: Actual measured execution times, frame counts, and CUDA VRAM snapshots (`null` when CUDA is unavailable).
- `execution.log`: Captures `"basira"` logger output during pipeline execution.

---

## 4. Kaggle Path & Dependency Configuration

- **Read-Only Inputs (`/kaggle/input/`):** `PROJECT_ROOT`, `YOLO_WEIGHTS_PATH` (`best.pt`), `DATA_YAML_PATH`, `BOTSORT_CONFIG_PATH`, and `VIDEO_PATH` are configurable in Cell 4 and validated before execution.
- **Writable Outputs (`/kaggle/working/`):** `STORAGE_DIR` (`/kaggle/working/basira_runtime/storage`) and `OUTPUT_DIR` (`/kaggle/working/basira_runtime/outputs`) are created under `/kaggle/working/`.
- **Dependencies (`requirements-kaggle.txt`):** Installs `ultralytics>=8.3.0`, `transformers>=4.49.0`, `accelerate>=0.34.0`, `bitsandbytes>=0.43.0`, `qwen-vl-utils>=0.0.8`, `pydantic>=2.0.0`, `pyyaml>=6.0.0` without overwriting Kaggle's pre-installed CUDA PyTorch/OpenCV stack.

---

## 5. Verification Status Matrix

| Category | Status | Details |
| :--- | :--- | :--- |
| **Implemented & Tested (Mock/Synthetic)** | Passed | `tests/test_phase3_notebook_adapter.py` (**4/4 passed**): strict mock rejection, no duplicate detection (`detect_calls == sampled_frame_count`), sequential `detector_unload -> vlm_load -> vlm_analyze -> vlm_unload`, all JSON/TXT/JPEG/`execution.log` exports, `en`/`ar` descriptions, OpenCV-readable `annotated_video.mp4`, error cleanup, and 16-cell `.ipynb` validation. |
| **Existing Suites Re-Verified (Mock)** | Passed | `tests/test_phase2_understanding.py` (**9/9 passed**), `tests/test_phase1_mvp.py` (**5/5 passed**). |
| **Compile Checks** | Passed | `python3 -m py_compile` on `video_annotator.py`, `result_serializer.py`, `notebook_runner.py`. |
| **Requires Real Kaggle GPU Validation** | **Not Executed** | Real `best.pt` YOLO11 inference, real Ultralytics `BOTSORT` tracking, 4-bit `Qwen2.5-VL-7B-Instruct` loading/inference, and real CUDA VRAM telemetry have **not** been executed in this sandbox VM (no GPU, no `best.pt`, no `torch`/`ultralytics`/`transformers`/`bitsandbytes`). |

---

## 6. Instructions for Importing into Kaggle

1. Upload `basira_video_engine/` as a Kaggle Dataset (e.g., `basira-project`).
2. Upload your custom `best.pt` as a Kaggle Dataset (e.g., `basira-yolo-model`).
3. Upload your sample video(s) as a Kaggle Dataset (e.g., `basira-test-videos`).
4. Import `Basira_Full_Pipeline.ipynb` into Kaggle, enable **GPU T4 x2** or **GPU P100** + **Internet** (for `pip` and `Qwen/Qwen2.5-VL-7B-Instruct` download), attach the three datasets, update Cell 4 paths if your dataset slugs differ, and run all cells.
