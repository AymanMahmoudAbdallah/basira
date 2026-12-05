"""DEV ONLY: runs the real API with the project's MOCK detector/VLM so the frontend can be
tested without a GPU. Results are flagged is_mock_* and the UI shows a warning.
Usage: BASIRA_API_TOKEN=... BASIRA_ALLOWED_ORIGINS=http://localhost:8080 python scripts/dev_stub_server.py"""
import os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import uvicorn
from app.api.main import create_app
from app.api.settings import ApiSettings
from app.core.config import BasiraConfig
from app.core.vlm_config import Phase2Config
from app.services.api_pipeline import build_result_payload
from app.services.detection_service import MockDetectionService
from app.services.notebook_runner import run_basira_notebook_pipeline
from app.services.vlm_service import MockVLMService
from app.utils.class_mapping import load_configured_class_names

ROOT = Path(__file__).resolve().parents[1]
STEP = float(os.environ.get("STUB_STEP_SEC", "1.0"))


class MockPipelineRunner:
    def __init__(self):
        self._ready_at = time.time() + float(os.environ.get("STUB_LOAD_SEC", "3"))
        self.classes_map = load_configured_class_names(dataset_yaml_path=ROOT / "models" / "data.yaml")

    def classes(self): return self.classes_map
    def is_ready(self): return time.time() >= self._ready_at
    def status(self):
        return {"pipeline": "ready" if self.is_ready() else "initializing",
                "detector": {"status": "mock"}, "vlm": {"status": "mock"},
                "gpu": {"available": False, "count": 0, "names": []}, "error": None}
    def warmup(self): pass
    def recover_after_error(self): pass
    def shutdown(self): pass
    def run(self, job, progress):
        def slow(stage, state):
            progress(stage, state); time.sleep(STEP)
        p1 = BasiraConfig(storage_dir=job.work_dir / "st", allow_mock_fallback=True); p1.ensure_directories()
        p2 = Phase2Config(allow_mock_vlm_fallback=True)
        res = run_basira_notebook_pipeline(
            video_path=job.video_path, output_dir=job.work_dir / "out", target_class=job.target_class,
            language=job.params.get("language", "en"), storage_dir=job.work_dir / "st", render_video=False,
            allow_mock_for_testing=True, detector=MockDetectionService(p1), vlm_service=MockVLMService(p2),
            phase2_config=p2, progress_callback=slow, keep_vlm_loaded=True)
        return build_result_payload(res, job)


if __name__ == "__main__":
    st = ApiSettings.from_env(); st.preload_models = False
    uvicorn.run(create_app(MockPipelineRunner(), st), host="127.0.0.1", port=int(os.environ.get("BASIRA_PORT", "8000")), log_level="warning")
