# Basira Phase 6 — Kaggle Real GPU Validation Guide

Follow these steps to execute the complete Phase 1–5 Basira pipeline on a Kaggle GPU runtime (`Tesla T4` or `P100`) with real `best.pt`, `BoT-SORT`, `sample2.mp4`, and 4-bit `Qwen/Qwen2.5-VL-7B-Instruct`.

## 1. Download the Project Package
Download `basira_video_engine_phase6_kaggle.zip` from this delivery.

## 2. Upload the Project to Kaggle
1. Go to Kaggle -> **Datasets** -> **New Dataset**.
2. Upload `basira_video_engine_phase6_kaggle.zip` (Kaggle automatically extracts ZIPs into `/kaggle/input/<dataset-slug>/basira_video_engine/`) **or** upload the ZIP directly into a Kaggle Notebook and extract it under `/kaggle/working/basira_video_engine/`.

## 3. Attach the `best.pt` Dataset
Attach your Kaggle Input dataset containing the custom 20-class YOLO11 checkpoint `best.pt` (for example `/kaggle/input/<weights-dataset>/best.pt`).

## 4. Attach the `sample2.mp4` Dataset
Attach your Kaggle Input dataset containing `sample2.mp4` (for example `/kaggle/input/<video-dataset>/sample2.mp4`).

## 5. Enable GPU Accelerator
In your Kaggle Notebook **Settings**:
- **Accelerator:** `GPU T4 x2` or `GPU T4` (or `P100`)
- **Internet:** `On` (required if downloading `Qwen/Qwen2.5-VL-7B-Instruct` from Hugging Face or installing missing packages from `requirements-kaggle-extra.txt`)

## 6. Open the Provided Notebook
Import or open `notebooks/Basira_Phase6_Kaggle.ipynb` inside Kaggle.

## 7. Set Asset Paths (If Needed)
Cell 2 automatically searches `/kaggle/input`, `/kaggle/working`, and the current directory for:
- `basira_video_engine` repository
- `best.pt`
- `sample2.mp4`
- `models/data.yaml`

If multiple files with the same name exist across attached datasets, set the explicit paths in Cell 2 via:
- `CUSTOM_REPO_DIR`
- `CUSTOM_BEST_PT`
- `CUSTOM_SAMPLE_VIDEO`
- `CUSTOM_DATA_YAML`

## 8. Execute Notebook Cells in Order (Cells 1–16)
Run **Cells 1 through 16** sequentially:
- **Cell 1:** Environment inventory (Python, PyTorch, CUDA, GPU, VRAM, Ultralytics, Transformers, OpenCV, Accelerate, BitsAndBytes, `qwen_vl_utils`).
- **Cell 2:** Locate repository, `best.pt`, `sample2.mp4`, and `models/data.yaml`.
- **Cell 3:** Copy repository to writable `/kaggle/working/basira_video_engine/`.
- **Cell 4:** Verify dependencies (and show compatible `pip install -r requirements-kaggle-extra.txt` command if any package is missing).
- **Cell 5:** Validate `best.pt` 20-class agreement against `models/data.yaml` and `sample2.mp4` metadata.
- **Cell 6:** Enforce `ALLOW_MOCK_FALLBACK=False` and `ALLOW_MOCK_VLM_FALLBACK=False`.
- **Cell 7–14:** Run real YOLO11, BoT-SORT target + context tracking, relationships, temporal events, clip selection, RGB payload prep, 4-bit Qwen2.5-VL-7B-Instruct inference, `EvidenceReconciler`, and `DescriptionGenerator`.
- **Cell 15:** Measure cold-start vs warm execution timings and peak GPU memory.
- **Cell 16:** Save all artifacts to `/kaggle/working/phase6_artifacts/`.

Alternatively, after Cell 3, you can run the CLI script directly from `/kaggle/working/basira_video_engine/`:
```bash
python3 scripts/validate_real_gpu.py \
  --video /kaggle/input/<video-dataset>/sample2.mp4 \
  --target-class Laptop \
  --model-path /kaggle/input/<weights-dataset>/best.pt \
  --data-yaml models/data.yaml \
  --language en \
  --output-dir /kaggle/working/phase6_artifacts
```

## 9. Find Output Artifacts
All generated outputs are saved under `/kaggle/working/phase6_artifacts/`:
- `environment.json`, `model_inventory.json`, `video_metadata.json`
- `detection_results.json`, `tracking_results.json`, `context_tracking_results.json`, `relationship_results.json`
- `temporal_events.json`, `selected_frames.json`, `vlm_payload_metadata.json`
- `qwen_structured_output.json`, `reconciliation_report.json`, `final_description.json`
- `performance_metrics.json`, `regression_comparison.json`, `phase6_execution.log`

## 10. Download the Final Validation Results
In Kaggle's right-hand **Output** pane (`/kaggle/working/phase6_artifacts/`), download the JSON/log artifacts (or zip `/kaggle/working/phase6_artifacts/`) and share them back to complete the final real-GPU report.
