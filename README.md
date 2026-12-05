# Basira Video Understanding Engine

Target-centric general scene understanding system combining custom 20-class YOLO11 detection, BoT-SORT target and independent context tracking, deterministic spatial/temporal scene relationships, uncertainty-preserving temporal event extraction, event-adaptive clip selection, 4-bit `Qwen/Qwen2.5-VL-7B-Instruct` visual reasoning, and evidence-reconciled description generation.

## Project Structure

```text
basira_video_engine/
├── app/
│   ├── core/          # Configuration (BasiraConfig, Phase2Config) & logging
│   ├── schemas/       # Pydantic schemas (video, result, understanding)
│   ├── services/      # Detection, tracking, relationships, events, clip selection, VLM, reconciliation, description
│   └── utils/         # Class mapping & utilities
├── configs/           # BoT-SORT & ByteTrack YAML configs
├── models/            # data.yaml (20 Basira classes)
├── app/api/           # FastAPI app (/health, /api/classes, /api/analyze, /api/jobs/...)
├── app/workers/       # single-GPU-worker job manager
├── frontend/          # static GitHub Pages site (no build step)
├── .github/workflows/ # Pages deployment workflow
├── notebooks/         # Basira_Updated.ipynb (deploy + original validation), Basira_Phase6_Kaggle.ipynb
├── scripts/           # phase6_preflight.py, validate_real_gpu.py
├── tests/             # Phase 1-5 & adapter test suites
├── requirements.txt
├── requirements-kaggle.txt
├── requirements-kaggle-extra.txt
└── README_KAGGLE_PHASE6.md
```

## Web deployment (GitHub Pages + Kaggle API)

The repository now includes a FastAPI service (`app/api`, `app/workers`, `app/services/api_pipeline.py`), a static frontend (`frontend/`), a GitHub Pages workflow (`.github/workflows/pages.yml`) and `notebooks/Basira_Updated.ipynb`. **Live site: https://aymanmahmoudabdallah.github.io/basira/** (GitHub Pages, deployed from `frontend/` by GitHub Actions). See `README_DEPLOYMENT.md`.

## Quick Validation (Local / Sandbox Tests)

```bash
python3 tests/test_phase1_general_detection.py
python3 tests/test_phase1_mvp.py
python3 tests/test_phase2_context_and_relationships.py
python3 tests/test_phase2_understanding.py
python3 tests/test_phase3_temporal_events.py
python3 tests/test_phase3_notebook_adapter.py
python3 tests/test_phase4_clip_selection.py
python3 tests/test_phase5_vlm_and_description.py
python3 -m pytest -q tests/        # includes API, notebook and repository integrity tests
```

For real-GPU Phase 6 validation on Kaggle, follow `README_KAGGLE_PHASE6.md`.
