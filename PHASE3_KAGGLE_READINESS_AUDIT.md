# Phase 3.0 — Basira Kaggle Deployment Readiness & Integration Audit

**Audit Date:** 2026-12-04  
**Repository:** `basira_video_engine/`  
**Audit Scope:** Read-only inspection of all source modules, configs, schemas, tests, and scripts to assess readiness for standalone Kaggle GPU Notebook deployment (Phase 3.1).

---

## 1. Executive Summary

The `basira_video_engine` repository is **architecturally ready for Kaggle Notebook integration via a thin notebook-facing adapter (Phase 3.1)**, with **zero dependency on FastAPI or external task queues**. Its core entry point, `run_phase2_understanding()` in `app/services/pipeline_understanding.py`, executes the full end-to-end flow synchronously on a local video file path, supports English (`en`) and Arabic (`ar`), enforces strict non-mock validation when `ALLOW_MOCK_FALLBACK=false` and `ALLOW_MOCK_VLM_FALLBACK=false`, and manages sequential GPU offload between YOLO11 and 4-bit Qwen2.5-VL-7B-Instruct.

However, **four concrete gaps** must be addressed in Phase 3.1 before delivering the final user-facing Kaggle Notebook:
1. **Output Serialization & File Exports:** The pipeline returns in-memory Pydantic models (`Phase2UnderstandingResult`) and writes to SQLite (`basira_memory.db`), but does **not** write `outputs/` artifacts (`annotated_video.mp4`, `detections.json`, `tracking_results.json`, `events.json`, `selected_clips/`, `vlm_analysis.json`, `final_description.txt`, `metrics.json`, `execution.log`).
2. **Annotated Video & Visual Rendering:** No OpenCV bounding-box/Track-ID video renderer or notebook display helper exists yet.
3. **Kaggle Dataset Path & Read-Only Input Wiring:** `STORAGE_DIR` defaults to `app/storage` (relative to `PROJECT_ROOT`), which fails if the project itself is mounted under read-only `/kaggle/input/`. `STORAGE_DIR` must be explicitly directed to `/kaggle/working/...`.
4. **Real GPU Execution Pending:** `best.pt`, `ultralytics`, `torch`, `transformers`, `accelerate`, `bitsandbytes`, and CUDA are unavailable in the development sandbox; real-model inference and VRAM telemetry must be executed on Kaggle GPU in Phase 3.1.

---

## 2. Actual Repository State

Inspected files in `basira_video_engine/`:

| File | Purpose | Verified State |
| :--- | :--- | :--- |
| `app/core/config.py` | `BasiraConfig`, `get_config()` | Complete; env-backed via `field(default_factory=...)`; `PROJECT_ROOT` resolved via `Path(__file__).resolve().parents[2]`. |
| `app/core/vlm_config.py` | `Phase2Config`, `get_phase2_config()` | Complete; env-backed via `field(default_factory=...)`; defaults `VLM_MODEL_ID="Qwen/Qwen2.5-VL-7B-Instruct"`, `VLM_QUANTIZATION="4bit"`, `VLM_MAX_IMAGE_SIDE=768`. |
| `app/core/logging.py` | `get_logger()` | Stdout `StreamHandler` only; no file handler (`execution.log` not yet written). |
| `app/schemas/video.py` | `VideoMetadata`, `VideoUploadRecord` | Pydantic models for video metadata and job registration. |
| `app/schemas/result.py` | `DetectionItem`, `TrackedDetectionItem`, `TrackTrajectory`, `Phase1TrackingResult` | Complete Phase 1 output schemas. |
| `app/schemas/understanding.py` | `TemporalEvent`, `SelectedFrameMeta`, `SelectedClipSegment`, `VLMAnalysisResult`, `EvidenceClaim`, `Phase2UnderstandingResult` | Complete Phase 2 output schemas. |
| `app/utils/class_mapping.py` | `load_class_names_from_yaml()`, `load_configured_class_names()`, `resolve_target_class()` | Dynamic class loading from `data.yaml` or `.txt`; fuzzy/plural resolution; never hardcodes COCO. |
| `app/services/video_upload.py` | `validate_and_store_video_stream()`, `register_local_video()`, `extract_video_metadata()` | Validates extension/size, copies video to `storage_dir/uploads/<job_id>/source<ext>`, extracts OpenCV metadata. |
| `app/services/video_preprocessor.py` | `iter_sampled_frames()`, `SampledFrame` | Streams frames sequentially via OpenCV without loading video into RAM; preserves `CAP_PROP_POS_MSEC` timestamps. |
| `app/services/detection_service.py` | `YOLODetectionService`, `MockDetectionService`, `build_detection_service()` | Real YOLO11 inference, `data.yaml` class-index cross-check, competing-class/area filters, `unload()` with `gc.collect()` + `cuda.empty_cache()`. |
| `app/services/tracking_service.py` | `CameraTrackingSession`, `_create_tracker()`, `FallbackIoUTracker`, `extract_appearance_descriptor()` | Wraps Ultralytics `BOTSORT`/`BYTETracker` + 6-signal reconciliation; strict mode refuses `FallbackIoUTracker` when `allow_mock_fallback=False`. |
| `app/services/memory_store.py` | `MemoryStore`, `ObjectMemoryService` | Thread-safe SQLite WAL database (`objects`, `observations`, `events`, `frame_refs`). |
| `app/services/event_adapter.py` | `EventDetector`, `EventRules`, `EventPipeline` | Emits `OBJECT_APPEARED`, `OBJECT_MOVED`, `OBJECT_TEMPORARILY_LOST`, `OBJECT_DISAPPEARED`, `OBJECT_LEFT_FRAME`, `OBJECT_REAPPEARED`, `OBJECT_REENTERED_FRAME` with async SQLite writer thread. |
| `app/services/event_extractor.py` | `TemporalEventExtractor` | Maps Phase 1 events + trajectory heuristics to `TemporalEvent`s; candidate actions tagged `uncertainty="uncertain"`. |
| `app/services/clip_selector.py` | `ClipSelector`, `SelectedFramePayload` | Pre/post context windows, segment merging, proportional quota allocation (`_allocate_segment_quotas`), uniform fallback when tracking is empty. |
| `app/services/vlm_service.py` | `QwenVLMService`, `MockVLMService`, `build_vlm_service()` | Configurable `VLM_MODEL_ID`, 4-bit/8-bit `BitsAndBytesConfig` (strict `bitsandbytes` check), interleaved timestamped frames, `_resize_for_vlm()`, `unload()`. |
| `app/services/description_generator.py` | `DescriptionGenerator` | Produces one chronological paragraph (`en` or `ar`) + `EvidenceClaim` list; keeps disappearance distinct from pickup/carrying/theft. |
| `app/services/pipeline_mvp.py` | `run_phase1_mvp()` | End-to-end Phase 1 orchestrator. |
| `app/services/pipeline_understanding.py` | `run_phase2_understanding()` | End-to-end Phase 1 + Phase 2 orchestrator with `try...finally` sequential GPU offload. |
| `app/api/__init__.py`, `app/workers/__init__.py` | Empty placeholders (0 bytes) | No FastAPI routes or background job workers exist yet. |
| `configs/basira_botsort.yaml` | BoT-SORT config (`gmc_method: sparseOptFlow`, `with_reid: False`) | Ready for Ultralytics `BOTSORT`. |
| `models/data.yaml` | 20 custom Basira classes (`0: Person` .. `19: Trash Bin`) | Note: line 1 has training path `/kaggle/working/basira_dataset` (ignored by `load_class_names_from_yaml`, which reads `names`). |
| `scripts/validate_real_gpu.py` | Real GPU smoke/validation script | Strict non-mock CLI script; note it does not instantiate `EventPipeline` (so `collected_events` stays empty in that script). |
| `tests/test_phase1_mvp.py`, `tests/test_phase2_understanding.py` | Mock/fallback verification suites | 5/5 Phase 1 and 9/9 Phase 2 tests pass in sandbox. |

---

## 3. Current Pipeline Entry Point

**Primary Entry Point:** `run_phase2_understanding()` in `app/services/pipeline_understanding.py`:

```python
def run_phase2_understanding(
    video_path: Path,
    target_class: str,
    phase1_config: BasiraConfig,
    phase2_config: Phase2Config,
    language: Optional[str] = None,
    detector: Optional[BaseDetectionService] = None,
    vlm_service: Optional[BaseVLMService] = None,
    phase1_result: Optional[Phase1TrackingResult] = None,
) -> Phase2UnderstandingResult
```

**Exact Answers to Entry-Point Questions:**
- **Which function should the Kaggle Notebook call?** `run_phase2_understanding(...)` (wrapped by a thin Phase 3.1 notebook adapter that handles `outputs/` serialization and annotated video rendering).
- **Does it execute the entire pipeline or only part of it?** It executes the entire Phase 1 + Phase 2 pipeline when `phase1_result=None`.
- **Does it require FastAPI or an HTTP request?** **No.** Pure Python call.
- **Does it require a background worker?** **No.** Runs synchronously; `EventPipeline` internally manages its own short-lived daemon writer thread and flushes/closes it inside `run_phase1_mvp()`'s `finally` block.
- **Can it receive a local video file path?** **Yes** (`video_path: Path`).
- **Can it receive a configurable language such as English or Arabic?** **Yes** (`language="en"` or `language="ar"`).
- **Does it return a complete result object?** **Yes** (`Phase2UnderstandingResult`), containing `temporal_events`, `selected_segments`, `vlm_analysis`, `evidence_claims`, and `final_description`. *(Note: `Phase1TrackingResult` tracks/detections are consumed internally and not attached to `Phase2UnderstandingResult` unless Phase 1 is invoked first and passed via `phase1_result=...`.)*
- **Are results saved to disk?** **Partially.** `register_local_video()` copies the video to `storage_dir/uploads/<job_id>/source<ext>` and `ObjectMemoryService` writes `basira_memory.db` to `storage_dir/basira_memory.db`. JSON exports, `final_description.txt`, `selected_clips/` images, `metrics.json`, `execution.log`, and `annotated_video.mp4` are **not** saved to disk.
- **Can the same pipeline process multiple videos sequentially?** **Yes.** Each call generates a new `job_id`, creates a fresh `CameraTrackingSession`, and unloads both `detector` and `vlm` in `finally` blocks.
- **Does it unload YOLO before loading Qwen?** **Yes**, when `phase2_config.sequential_gpu_offload=True` (default).
- **Does it release GPU memory after successful execution and exceptions?** **Yes.** Both `det.unload()` (around `run_phase1_mvp`) and `vlm.unload()` (around `vlm.analyze_segments`) are inside `try...finally` blocks.

**Adapter Need Identified (for Phase 3.1, not implemented here):** Because `run_phase2_understanding()` does not return `Phase1TrackingResult` when it runs Phase 1 internally, a thin Phase 3.1 notebook adapter should either call `run_phase1_mvp()` -> save detections/tracks/annotated video -> pass `phase1_result=...` into `run_phase2_understanding()`, or wrap both cleanly while exporting all `outputs/` files.

---

## 4. Pipeline Dependency Graph

```text
run_phase2_understanding(video_path, target_class, phase1_config, phase2_config, language)
  ├── [Phase 1] run_phase1_mvp(video_path, target_class, phase1_config)
  │     ├── register_local_video()               [app/services/video_upload.py]
  │     ├── build_detection_service()            [app/services/detection_service.py]
  │     ├── CameraTrackingSession                [app/services/tracking_service.py]
  │     ├── ObjectMemoryService                [app/services/memory_store.py]
  │     ├── EventPipeline / EventDetector        [app/services/event_adapter.py]
  │     └── iter_sampled_frames()                [app/services/video_preprocessor.py]
  ├── [Cleanup] detector.unload()                [try...finally]
  ├── [Module E] TemporalEventExtractor.extract()[app/services/event_extractor.py]
  ├── [Module F] ClipSelector.plan_segments() + extract_frames_for_segments()
  ├── [Module G] build_vlm_service() -> load() -> analyze_segments() -> unload() [try...finally]
  └── [Module H] DescriptionGenerator.generate() [app/services/description_generator.py]
```

---

## 5. FastAPI and Worker Independence

| Component | Exists | Required in Kaggle | Directly Reusable | Required Adaptation |
| :--- | :--- | :--- | :--- | :--- |
| FastAPI app / HTTP routes (`app/api/`) | Placeholder only (0 bytes) | No | N/A | None (do not use in Kaggle) |
| Background job workers (`app/workers/`) | Placeholder only (0 bytes) | No | N/A | None (do not use in Kaggle) |
| `video_upload.py` (`register_local_video`) | Yes | Yes | Yes | Pass `storage_dir` under `/kaggle/working/` |
| `video_preprocessor.py` (`iter_sampled_frames`) | Yes | Yes | Yes | None |
| `detection_service.py` (`YOLODetectionService`) | Yes | Yes | Yes | Provide `best.pt` via `MODEL_PATH` |
| `tracking_service.py` (`CameraTrackingSession`) | Yes | Yes | Yes | None (BoT-SORT via `ultralytics`) |
| `memory_store.py` (`ObjectMemoryService`) | Yes | Optional / Yes | Yes | Point `storage_dir` to `/kaggle/working/` |
| `event_adapter.py` (`EventPipeline`) | Yes | Yes | Yes | None |
| `event_extractor.py` (`TemporalEventExtractor`) | Yes | Yes | Yes | None |
| `clip_selector.py` (`ClipSelector`) | Yes | Yes | Yes | Optionally save selected frame JPEGs in adapter |
| `vlm_service.py` (`QwenVLMService`) | Yes | Yes | Yes | Ensure internet or local `/kaggle/input/` HF weights |
| `description_generator.py` (`DescriptionGenerator`) | Yes | Yes | Yes | Optionally enrich with `vlm_result` summary fields |
| `pipeline_understanding.py` (`run_phase2_understanding`) | Yes | Yes | Mostly | Add thin Phase 3.1 adapter for `outputs/` + annotated video |

**Decision:** The Kaggle Notebook should **call a thin Phase 3.1 notebook-facing adapter** that invokes the existing `run_phase1_mvp()` + `run_phase2_understanding(phase1_result=...)` synchronously—**not** FastAPI, **not** background workers, and **not** a duplicate detection/tracking/VLM implementation.

---

## 6. Kaggle Environment Compatibility

| Package | In `requirements.txt` | Kaggle Pre-installed Status | Category | Notes / Version Sensitivity |
| :--- | :--- | :--- | :--- | :--- |
| `torch>=2.2.0` | Yes | Usually pre-installed (CUDA 12.x) | Required | Use Kaggle's CUDA PyTorch; do not overwrite blindly |
| `ultralytics>=8.3.0` | Yes | Not pre-installed by default | Required | Provides YOLO11 + `BOTSORT` / `BYTETracker` |
| `transformers>=4.49.0` | Yes | Older version often pre-installed | Required | **Version-sensitive:** `Qwen2_5_VLForConditionalGeneration` requires `>=4.49.0` |
| `accelerate>=0.34.0` | Yes | Often pre-installed | Required | Needed for `device_map="auto"` |
| `bitsandbytes>=0.43.0` | Yes | Not pre-installed by default | Required | Required for `VLM_QUANTIZATION=4bit` |
| `qwen-vl-utils>=0.0.8` | Yes | Not pre-installed | Required | Official Qwen2.5-VL utility ecosystem |
| `pillow>=10.0.0` | Yes | Pre-installed | Required | Used in `QwenVLMService.analyze_segments()` |
| `opencv-python>=4.9.0`, `numpy>=1.26.0`, `scipy>=1.11.0`, `pyyaml>=6.0.0`, `pydantic>=2.0.0` | Yes | Pre-installed | Required | Core CV, tracking, and schemas |
| `fastapi`, `uvicorn`, `python-multipart` | Yes | Not needed in Kaggle | Web-only | Unnecessary for Kaggle Notebook execution |
| `pytest`, `httpx` | Yes | Pre-installed / dev | Dev-only | Useful only for running `tests/` |

**Proposed Kaggle Dependency Install Command (do not blindly replace Kaggle's `torch`):**
```bash
pip install -q "ultralytics>=8.3.0" "transformers>=4.49.0" "accelerate>=0.34.0" "bitsandbytes>=0.43.0" "qwen-vl-utils>=0.0.8"
```
**Kaggle Platform Assumptions:**
- **Internet Access:** Required at runtime if downloading `Qwen/Qwen2.5-VL-7B-Instruct` (~15 GB HF Hub weights) and `pip` packages; if internet is disabled, wheels and Qwen weights must be attached as Kaggle Datasets.
- **Read-Only Inputs vs Writable Outputs:** `/kaggle/input/*` is strictly read-only; `/kaggle/working/*` is writable (~20 GB disk limit—note Qwen2.5-VL-7B HF cache uses ~15 GB, so monitor `/root/.cache/huggingface` or `/kaggle/working` disk space!).
- **Session Limits & GPU:** Kaggle T4 x2 / P100 (16 GB VRAM per GPU) fits sequential YOLO11 + 4-bit Qwen2.5-VL-7B-Instruct; single-video runs take ~30–90s (well within 9–12h session limits).

---

## 7. Kaggle Storage and Asset Mapping

```text
/kaggle/input/
    basira-project/             # Uploaded basira_video_engine/ source + configs/ + models/data.yaml
    basira-yolo-model/          # Uploaded custom best.pt
    basira-test-videos/         # User test videos (.mp4/.avi/.mov)
    qwen-model/                 # Optional: local Qwen2.5-VL-7B-Instruct snapshot if offline

/kaggle/working/
    basira_runtime/
        storage/                # BasiraConfig.storage_dir (uploads/, basira_memory.db, memory_frames/)
        outputs/                # Phase 3.1 exported artifacts per job
            annotated_video.mp4
            detections.json
            tracking_results.json
            events.json
            selected_clips/
            vlm_analysis.json
            final_description.txt
            metrics.json
            execution.log
```

**Path Audit:**
- `BasiraConfig` resolves relative paths against `PROJECT_ROOT`. If `basira_video_engine` is mounted in read-only `/kaggle/input/basira-project/`, **default `STORAGE_DIR=app/storage` will fail with `PermissionError`**. Always pass `storage_dir=Path("/kaggle/working/basira_runtime/storage")` (or set `STORAGE_DIR`).
- `models/data.yaml` contains `path: /kaggle/working/basira_dataset` on line 1 (a leftover training-time field); `load_class_names_from_yaml()` only reads `names:`, so it is safe, though worth noting.
- No Windows-specific path separators (`\`) exist in `app/`.

---

## 8. YOLO Integration Readiness

- **Location:** `BasiraConfig.model_path` (`MODEL_PATH`, default `models/best.pt`).
- **Class Loading & Cross-Check:** `YOLODetectionService.__init__` loads `YOLO(str(config.model_path))`, reads `self._model.names`, and cross-checks all 20 class indices and names against `config.dataset_yaml_path` (`models/data.yaml`), raising `RuntimeError` on mismatch when `allow_mock_fallback=False`.
- **Inference & Conversion:** `detect_frame()` runs `self._model.predict(..., half=use_fp16)` inside `torch.inference_mode()`, applies `min_box_area_ratio`, `max_box_area_ratio`, and `enable_competing_class_filter`, moves `raw_boxes_obj[idx_tensor].cpu().numpy()` to CPU, and returns `FrameDetections`.
- **Unloading:** `YOLODetectionService.unload()` deletes `self._model`, sets `self._model = None`, runs `gc.collect()`, and calls `torch.cuda.empty_cache()`.
- **Kaggle Readiness:** **Ready** (code-verified; requires real `best.pt` + `ultralytics` on Kaggle GPU to execute).

---

## 9. BoT-SORT Integration Readiness

- **Initialization:** `CameraTrackingSession` calls `_create_tracker(config)` in `app/services/tracking_service.py`.
- **Strict Mode:** When `allow_mock_fallback=False`, missing `configs/basira_botsort.yaml` raises `FileNotFoundError`, and missing `ultralytics` raises `RuntimeError` (never falls back to `FallbackIoUTracker`).
- **Configuration:** Loads `configs/basira_botsort.yaml` and overrides `tracker_type="botsort"`, `gmc_method="sparseOptFlow"` (if `enable_camera_motion_compensation=True`), `with_reid=False`, and `track_buffer`/`match_thresh` from `BasiraConfig`.
- **Reconciliation:** Pairs BoT-SORT output with 6-signal HSV+Lab appearance + motion reconciliation (`_compute_reconcile_score`) and job-scoped `object_uid = f"{job_id}:{session_id}:{track_id}"`.
- **Kaggle Readiness:** **Ready** (requires `ultralytics>=8.3.0` on Kaggle to execute real `BOTSORT`).

---

## 10. Qwen2.5-VL Integration Readiness

- **Model ID / Path:** `Phase2Config.vlm_model_id` (`VLM_MODEL_ID`, default `"Qwen/Qwen2.5-VL-7B-Instruct"`). Supports either a HuggingFace Hub ID or a local `/kaggle/input/qwen-model` directory path.
- **Processor & Model:** Uses `AutoProcessor.from_pretrained(vlm_model_id)` and `Qwen2_5_VLForConditionalGeneration` (falling back to `AutoModelForImageTextToText`).
- **4-Bit Quantization:** When `vlm_quantization="4bit"` and `torch.cuda.is_available()`, verifies `import bitsandbytes` (raising `RuntimeError` if missing and `allow_mock_vlm_fallback=False`) and configures `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch_dtype, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")`. Cannot silently fall back to unquantized loading in strict mode.
- **Image & Temporal Formatting:** `_resize_for_vlm()` caps longest side to `vlm_max_image_side` (`768`), `_build_qwen_messages()` interleaves `[Frame i at X.XXs]` with each PIL image, and `_build_vlm_prompt()` instructs Qwen to reason about temporal changes across consecutive frames without claiming pickup/carrying/placement/theft from disappearance alone.
- **Kaggle Readiness:** **Ready** (code-verified; requires `transformers>=4.49.0`, `accelerate`, `bitsandbytes`, and GPU on Kaggle to execute).

---

## 11. GPU Memory Lifecycle Audit

```text
Load YOLO (YOLODetectionService.__init__)
  -> Run Detection & Tracking (FrameDetections stores CPU numpy arrays only; results local to detect_frame)
  -> Unload YOLO in try...finally (del self._model -> self._model = None -> gc.collect() -> torch.cuda.empty_cache())
  -> Load Qwen 4-bit (QwenVLMService.load)
  -> Run Visual Understanding (inputs/output_ids inside torch.inference_mode())
  -> Unload Qwen in try...finally (del self._model, self._processor -> gc.collect() -> torch.cuda.empty_cache())
  -> Generate Final Report (CPU-only DescriptionGenerator)
```

**Memory Safety Findings:**
- `FrameDetections` converts `raw_boxes_obj` to CPU NumPy immediately (`cpu().numpy()`), so no YOLO CUDA tensors persist across frames.
- Both `det.unload()` and `vlm.unload()` are in `try...finally` blocks in `run_phase2_understanding()`.
- **Caveat for Kaggle:** Calling `run_phase2_understanding()` with `phase1_result` pre-computed requires the caller (Phase 3.1 adapter) to call `detector.unload()` explicitly before `run_phase2_understanding()` loads Qwen. Also, PyTorch's CUDA caching allocator may keep small reserved blocks; `torch.cuda.synchronize()` + `gc.collect()` + `torch.cuda.empty_cache()` handles standard fragmentation on a 16 GB T4/P100.

---

## 12. Input and Output Contracts

**Notebook-Facing Input Contract:**
- `video_path`: e.g. `"/kaggle/input/basira-test-videos/sample.mp4"` (supported directly by `register_local_video()`).
- `target_class`: e.g. `"Mobile Phone"` (one of the 20 classes in `models/data.yaml`).
- `output_dir`: e.g. `"/kaggle/working/basira_runtime/outputs"` (NOT yet consumed by `run_phase2_understanding()`; needed by Phase 3.1 adapter).
- `language`: `"en"` or `"ar"` (supported directly by `run_phase2_understanding()`).
- Additional required config: `MODEL_PATH`, `DATASET_YAML_PATH`, `TRACKER_CONFIG_PATH`, `STORAGE_DIR` (must be writable `/kaggle/working/...`), `SAMPLING_FPS`, `CONF_THRESHOLD`, `MAX_VLM_FRAMES`, `VLM_MODEL_ID`, `VLM_QUANTIZATION="4bit"`, `ALLOW_MOCK_FALLBACK=false`, `ALLOW_MOCK_VLM_FALLBACK=false`.

**Proposed `outputs/` Structure vs Current Implementation Status:**

| Proposed Output | Current Status | Source in Codebase |
| :--- | :--- | :--- |
| `outputs/annotated_video.mp4` | **Not implemented** | Needs Phase 3.1 renderer using `TrackTrajectory.bbox_history` / `timestamps_sec` |
| `outputs/detections.json` | **Available only in internal structures** | `FrameDetections` during Phase 1 loop (not stored on `Phase1TrackingResult`) |
| `outputs/tracking_results.json` | **Available only in internal structures** | `Phase1TrackingResult.tracks` + `basira_memory.db` (`objects` table) |
| `outputs/events.json` | **Available only in internal structures** | `Phase1TrackingResult.events` + `Phase2UnderstandingResult.temporal_events` + `basira_memory.db` (`events` table) |
| `outputs/selected_clips/` | **Available only in internal structures** | `SelectedFramePayload` in `ClipSelector` (in-memory BGR arrays, not saved to disk) |
| `outputs/vlm_analysis.json` | **Available only in internal structures** | `Phase2UnderstandingResult.vlm_analysis` |
| `outputs/final_description.txt` | **Available only in internal structures** | `Phase2UnderstandingResult.final_description` |
| `outputs/metrics.json` | **Partially generated** | `inference_ms` / `tracking_time_ms` logged per frame, not aggregated into `metrics.json` |
| `outputs/execution.log` | **Not implemented** | `app/core/logging.py` logs to stdout only |

---

## 13. Result Visualization Readiness

- **Currently Reusable:** `Phase1TrackingResult` (`video_metadata`, `tracks` with `bbox_history` & `timestamps_sec`), `Phase2UnderstandingResult` (`temporal_events`, `selected_segments`, `vlm_analysis`, `final_description`, `evidence_claims`).
- **Must Be Implemented in Phase 3.1:**
  1. OpenCV annotated video writer (`annotated_video.mp4`) drawing bounding boxes + `track_id` + class label + timestamp overlay.
  2. Notebook display helpers (HTML5 `<video>` player or frame strip, `SelectedFramePayload` thumbnail grid with timestamps, formatted event timeline table, VLM structured card, English/Arabic description display, and VRAM/latency summary table).

---

## 14. Testing and Verification Status

- **Unit & Mock Integration Tests (Executable without GPU/weights):**
  - `tests/test_phase1_mvp.py`: **5/5 passed** (`MockDetectionService` + `FallbackIoUTracker` on synthetic MP4).
  - `tests/test_phase2_understanding.py`: **9/9 passed** (`MockDetectionService` + `MockVLMService` + strict-mode failure checks).
- **Real-Model / GPU Script (Not yet executed on GPU):**
  - `scripts/validate_real_gpu.py`: Syntax-checked (`py_compile`), requires Kaggle/Colab GPU + `best.pt` + `ultralytics` + `transformers` + `bitsandbytes` + `Qwen2.5-VL-7B-Instruct`.
- **Missing Integration Tests (for Phase 3.1):**
  - End-to-end Phase 3.1 notebook adapter test verifying all `outputs/` files and `annotated_video.mp4` generation.
  - Real GPU validation run on Kaggle with `best.pt` and user's sample video.

**Minimal Validation Sequence for Phase 3.1 on Kaggle:**
1. Import project inside Kaggle (`sys.path` check). *(CPU)*
2. Validate all `/kaggle/input` and `/kaggle/working` paths. *(CPU)*
3. Load custom `best.pt` via `YOLODetectionService`. *(GPU)*
4. Validate 20 custom classes against `data.yaml`. *(GPU)*
5. Run YOLO inference on real video frames. *(GPU)*
6. Initialize and run real `BOTSORT` via `CameraTrackingSession`. *(GPU)*
7. Execute `TemporalEventExtractor`. *(CPU)*
8. Execute `ClipSelector`. *(CPU)*
9. Unload YOLO and verify VRAM release. *(GPU)*
10. Load `Qwen2.5-VL-7B-Instruct` in 4-bit. *(GPU)*
11. Run VLM inference and unload Qwen. *(GPU)*
12. Execute `DescriptionGenerator`. *(CPU)*
13. Render `annotated_video.mp4` and validate all exported `outputs/` files. *(CPU)*

---

## 15. Integration Risks

| Priority | Risk | Root Cause | Affected Components | Consequence | Recommended Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **High** | Read-only `/kaggle/input` write failure | Default `STORAGE_DIR=app/storage` is inside repo dir | `BasiraConfig`, `video_upload.py`, `memory_store.py` | `PermissionError` if repo is in `/kaggle/input/` | Explicitly set `STORAGE_DIR=/kaggle/working/basira_runtime/storage` |
| **High** | `transformers` version mismatch on Kaggle | Kaggle base image may ship `<4.49.0` without `Qwen2_5_VLForConditionalGeneration` | `vlm_service.py` | `ImportError` / `AttributeError` at VLM load | Upgrade `transformers>=4.49.0` in cell 1 |
| **High** | Missing `outputs/` & annotated video | `run_phase2_understanding()` returns in-memory Pydantic objects only | Notebook UX, Phase 3.1 | Users cannot watch annotated video or download JSONs | Implement thin Phase 3.1 export + annotation adapter |
| **Medium** | Disk space exhaustion from HF cache | `Qwen/Qwen2.5-VL-7B-Instruct` (~15 GB) + `/kaggle/working` ~20 GB cap | `vlm_service.py`, Kaggle disk | `OSError: No space left on device` | Set `HF_HOME` appropriately or attach Qwen as Kaggle Dataset |
| **Medium** | `run_phase2_understanding()` hides `Phase1TrackingResult` | When `phase1_result=None`, Phase 1 runs internally and isn't returned | `pipeline_understanding.py` | Adapter needs `tracks` for `tracking_results.json` & video rendering | In Phase 3.1 adapter, call `run_phase1_mvp()` -> `det.unload()` -> `run_phase2_understanding(phase1_result=...)` |
| **Low** | `DescriptionGenerator` under-utilizes some VLM fields | `important_interactions` & `movement_summary` not woven into final paragraph | `description_generator.py` | Final paragraph mostly reflects tracking events + `initial_visible_state` / `pickup_or_placement_assessment` | Tune `DescriptionGenerator` after inspecting real Qwen outputs |
| **Low** | `validate_real_gpu.py` skips `EventPipeline` | Script calls `session.update()` directly without `EventPipeline` | `scripts/validate_real_gpu.py` | `events` list in script's `p1_result` is empty | Use `run_phase1_mvp()` in Phase 3.1 adapter |

---

## 16. Missing Components

1. **Phase 3.1 Notebook Adapter (`app/services/notebook_runner.py` or similar):** Coordinates `run_phase1_mvp()`, `det.unload()`, `run_phase2_understanding(phase1_result=...)`, `outputs/` JSON/TXT serialization, `selected_clips/` frame saving, `metrics.json`, and `execution.log` file handler.
2. **Annotated Video Renderer:** OpenCV helper drawing bounding boxes, `track_id`, class name, and timestamp onto `annotated_video.mp4`.
3. **Kaggle Notebook (`.ipynb`):** Interactive 10-cell notebook with user configuration cell, dependency install, validation, pipeline execution, and visual inspection widgets.

---

## 17. Recommended Phase 3.1 Implementation Plan

1. Add a thin `notebook_runner` adapter (without duplicating detection/tracking/VLM logic) that runs `run_phase1_mvp()`, captures/saves `outputs/` artifacts + `annotated_video.mp4` + `selected_clips/` + `metrics.json` + `execution.log`, unloads YOLO in `try...finally`, and invokes `run_phase2_understanding(phase1_result=...)`.
2. Add unit tests for the export & annotation adapter using `MockDetectionService` and `MockVLMService`.
3. Build the Kaggle `.ipynb` notebook following the cell sequence in Appendix B.
4. Run `scripts/validate_real_gpu.py` and the Kaggle Notebook on a real Kaggle T4/P100 GPU with `best.pt` and a real sample video.

---

## 18. Final Readiness Assessment

**Verdict: READY FOR PHASE 3.1 (KAGGLE INTEGRATION) WITH MINOR ADAPTER WORK.**  
The core detection, BoT-SORT tracking, SQLite memory, event extraction, clip selection, 4-bit Qwen2.5-VL service, sequential GPU memory management, and description generation are cleanly decoupled from FastAPI/workers and verified in mock mode. Only the notebook-facing export/annotation adapter and `.ipynb` UI layer remain before real Kaggle GPU execution.

---

## Appendix A — Phase Status Matrix

| Area | Implementation Status | Kaggle Compatibility | Verification Status | Remaining Work |
| :--- | :--- | :--- | :--- | :--- |
| Video Upload & Preprocessing (Modules A & B) | Complete | Compatible (`storage_dir` -> `/kaggle/working`) | Verified (mock/synthetic) | None |
| Custom YOLO11 Detection (Module C) | Complete | Compatible | Code-verified; **unvalidated on GPU** | Run with real `best.pt` on Kaggle |
| BoT-SORT Tracking & Identity (Module D) | Complete | Compatible | Code-verified; **unvalidated on GPU** | Run with real `ultralytics` `BOTSORT` |
| SQLite Memory & EventPipeline | Complete | Compatible (`/kaggle/working`) | Verified (mock) | None |
| Temporal Event Extraction (Module E) | Complete | Compatible | Verified (unit tests) | None |
| Clip Selection (Module F) | Complete | Compatible | Verified (unit tests) | Save selected JPEGs to `selected_clips/` |
| Qwen2.5-VL 4-bit Service (Module G) | Complete | Compatible (`transformers>=4.49.0`) | Code-verified; **unvalidated on GPU** | Run 4-bit Qwen on Kaggle GPU |
| Description Generator (Module H) | Complete | Compatible | Verified (mock `en`/`ar`) | Optional enrichment from real VLM fields |
| Outputs Serialization & Annotated Video | **Not implemented** | N/A | Not started | Implement in Phase 3.1 |
| Kaggle Notebook (`.ipynb`) | **Not implemented** | N/A | Not started | Implement in Phase 3.1 |

---

## Appendix B — Exact Kaggle Notebook Execution Plan

| Cell | Title | Responsibility | Existing Modules Called | Required Inputs | Expected Outputs | Validation Criteria |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Environment & Dependencies | Install `ultralytics`, `transformers>=4.49.0`, `accelerate`, `bitsandbytes`, `qwen-vl-utils`; verify CUDA GPU | None (pip + `torch.cuda`) | Internet (or wheel dataset) | Installed packages + GPU/VRAM printout | `torch.cuda.is_available() == True` |
| 2 | User Configuration & Paths | Set `video_path`, `target_class`, `language`, `model_path`, `data_yaml`, `output_dir`, `storage_dir` | `BasiraConfig`, `Phase2Config` | Kaggle Dataset paths | Validated config objects | All input paths exist; `/kaggle/working` writable; `allow_mock_* == False` |
| 3 | Project Import & Class Check | Add project to `sys.path`, verify 20 classes from `data.yaml` | `load_configured_class_names`, `resolve_target_class` | `models/data.yaml`, `target_class` | 20-class table + resolved `(class_id, name)` | `len(classes) == 20` |
| 4 | Phase 1: Detection & BoT-SORT | Run YOLO11 + BoT-SORT + `MemoryStore` + `EventPipeline`, record VRAM & latency | `run_phase1_mvp`, `build_detection_service` | `video_path`, `BasiraConfig` | `Phase1TrackingResult`, `basira_memory.db` | `is_mock_inference == False`, `tracker_backend == "botsort"` |
| 5 | YOLO Unload & Annotated Video | Unload YOLO (`det.unload()`), render `annotated_video.mp4`, save `tracking_results.json` | `YOLODetectionService.unload` + Phase 3.1 renderer | `Phase1TrackingResult` | `annotated_video.mp4`, freed VRAM | VRAM drops; MP4 playable |
| 6 | Phase 2: Events, Clips & Qwen 4-bit | Run `TemporalEventExtractor`, `ClipSelector`, `QwenVLMService` (4-bit), `DescriptionGenerator`, unload Qwen | `run_phase2_understanding(phase1_result=...)` | `Phase1TrackingResult`, `Phase2Config` | `Phase2UnderstandingResult` | `is_mock_vlm == False`, `vlm.unload()` frees VRAM |
| 7 | Export Artifacts | Write `events.json`, `selected_clips/`, `vlm_analysis.json`, `final_description.txt`, `metrics.json`, `execution.log` | Phase 3.1 exporter | Phase 1 + Phase 2 results | Complete `outputs/` directory | All expected files non-empty on disk |
| 8 | Visual Inspection Dashboard | Display video info, annotated video player, tracks, event timeline, selected frames, VLM findings, description, metrics | `IPython.display`, `cv2`/`PIL` | `outputs/` files | Rendered notebook UI | User can inspect every stage & download `outputs/` |

---

## Appendix C — Required Asset Checklist

- **Source Code (`basira-project` Kaggle Dataset):** `app/` (all modules), `configs/basira_botsort.yaml`, `configs/basira_bytetrack.yaml`, `models/data.yaml`, `scripts/validate_real_gpu.py`, `requirements.txt`.
- **YOLO Weights (`basira-yolo-model` Kaggle Dataset):** `best.pt` (custom 20-class YOLO11 weights).
- **Test Videos (`basira-test-videos` Kaggle Dataset):** User `.mp4` / `.avi` / `.mov` sample videos.
- **Qwen2.5-VL Weights:** Downloaded at runtime from HuggingFace (`Qwen/Qwen2.5-VL-7B-Instruct`) or attached as `qwen-model` Kaggle Dataset.

---

## Appendix D — Exact Integration Contract

In Phase 3.1, create a thin adapter (e.g., `app/services/notebook_runner.py`) without duplicating any detection, tracking, or VLM code:

```python
def run_basira_notebook_pipeline(
    video_path: Path,
    target_class: str,
    output_dir: Path,
    storage_dir: Path,
    model_path: Path,
    dataset_yaml_path: Path,
    tracker_config_path: Path,
    language: str = "en",
    sampling_fps: float = 2.0,
    max_vlm_frames: int = 16,
    vlm_model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
) -> Dict[str, Any]:
    """
    1. Builds BasiraConfig(allow_mock_fallback=False, ...) & Phase2Config(allow_mock_vlm_fallback=False, ...).
    2. Instantiates det = build_detection_service(p1_cfg); runs run_phase1_mvp(..., detector=det) inside try/finally calling det.unload().
    3. Renders output_dir/annotated_video.mp4 and exports tracking_results.json from Phase1TrackingResult.
    4. Runs run_phase2_understanding(video_path=video_path, target_class=target_class, phase1_config=p1_cfg, phase2_config=p2_cfg, language=language, phase1_result=p1_res).
    5. Exports events.json, selected_clips/, vlm_analysis.json, final_description.txt, metrics.json, and execution.log.
    6. Returns summary dict with Phase1TrackingResult, Phase2UnderstandingResult, and output file paths.
    """
```

*(Why an adapter is needed: `run_phase2_understanding()` does not return `Phase1TrackingResult` when it runs Phase 1 internally, and neither `run_phase1_mvp()` nor `run_phase2_understanding()` writes `outputs/` JSONs, `annotated_video.mp4`, or `selected_clips/` to disk.)*

---

## Appendix E — Next Development Prompt (Phase 3.1 — Kaggle Environment Integration)

```text
Proceed with Phase 3.1 — Kaggle Environment Integration for `basira_video_engine/`.
Use `PHASE3_KAGGLE_READINESS_AUDIT.md` as the architectural specification.

Requirements:
1. Do NOT duplicate or rewrite existing Phase 1 (`run_phase1_mvp`, `YOLODetectionService`, `CameraTrackingSession`, `ObjectMemoryService`, `EventPipeline`) or Phase 2 (`TemporalEventExtractor`, `ClipSelector`, `QwenVLMService`, `DescriptionGenerator`, `run_phase2_understanding`) logic.
2. Implement a thin notebook-facing adapter `app/services/notebook_runner.py` (`run_basira_notebook_pipeline`) that:
   - Forces `allow_mock_fallback=False` and `allow_mock_vlm_fallback=False` by default (with an explicit `allow_mock_for_testing=False` flag for CI/sandbox tests).
   - Runs `run_phase1_mvp()` with `try...finally` calling `det.unload()`, then runs `run_phase2_understanding(..., phase1_result=p1_res)`.
   - Renders `output_dir/annotated_video.mp4` from `Phase1TrackingResult.tracks` (`bbox_history` / `timestamps_sec`).
   - Exports `tracking_results.json`, `events.json`, `selected_clips/*.jpg`, `vlm_analysis.json`, `final_description.txt`, `metrics.json`, and `execution.log` into `output_dir`.
3. Create a Kaggle-ready notebook `notebooks/basira_kaggle_runner.ipynb` following Appendix B of the audit report, using `/kaggle/input/...` for read-only assets and `/kaggle/working/basira_runtime/...` for `storage_dir` and `output_dir`.
4. Add `tests/test_phase3_notebook_adapter.py` to verify the full `outputs/` directory, `annotated_video.mp4`, and mock/strict flags using `MockDetectionService` and `MockVLMService`.
5. Run all Phase 1, Phase 2, and Phase 3.1 tests and report actual results without claiming real GPU validation until executed on Kaggle.
```
