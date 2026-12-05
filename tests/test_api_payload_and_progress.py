"""Runs the REAL orchestration code (notebook runner + phase 2) with the project's own
MockDetectionService / MockVLMService (allow_mock_for_testing=True) to check:
  * progress callbacks fire in order at stage boundaries,
  * keep_vlm_loaded keeps the VLM resident, default behaviour still unloads it,
  * build_result_payload maps the real result schema without errors.
This is NOT real YOLO/Qwen inference."""

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import BasiraConfig
from app.core.vlm_config import Phase2Config
from app.services.api_pipeline import build_result_payload
from app.services.detection_service import MockDetectionService
from app.services.notebook_runner import run_basira_notebook_pipeline
from app.services.vlm_service import MockVLMService
from app.workers.job_manager import Job


def _video(p: Path) -> Path:
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for i in range(30):
        f = np.full((240, 320, 3), 22, dtype=np.uint8)
        x = 20 + i * 6
        cv2.rectangle(f, (x, 50), (x + 50, 100), (225, 225, 225), -1)
        w.write(f)
    w.release()
    return p


class CountingVLM(MockVLMService):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.unloads = 0

    def unload(self):
        self.unloads += 1
        super().unload()


def _run(keep):
    tmp = Path(tempfile.mkdtemp(prefix="basira_api_"))
    vid = _video(tmp / "v.mp4")
    p1 = BasiraConfig(storage_dir=tmp / "st", allow_mock_fallback=True)
    p1.ensure_directories()
    p2 = Phase2Config(allow_mock_vlm_fallback=True)
    vlm = CountingVLM(p2)
    events = []
    res = run_basira_notebook_pipeline(
        video_path=vid, output_dir=tmp / "out", target_class="Laptop", storage_dir=tmp / "st",
        render_video=False, allow_mock_for_testing=True, detector=MockDetectionService(p1),
        vlm_service=vlm, phase2_config=p2, progress_callback=lambda s, st: events.append((s, st)),
        keep_vlm_loaded=keep,
    )
    return tmp, vid, res, vlm, events


def test_progress_order_and_keep_loaded():
    tmp, vid, res, vlm, events = _run(keep=True)
    assert vlm.unloads == 0
    order = [s for s, st in events if st == "started"]
    assert order == ["detection_tracking", "temporal_events", "clip_selection", "vlm_analysis",
                     "evidence_reconciliation", "final_description"]
    for s in order:  # every started stage also completed, in sequence
        assert events.index((s, "started")) < events.index((s, "completed"))
    job = Job(job_id="j1", video_path=vid, work_dir=tmp, target_class="Laptop", params={})
    payload = build_result_payload(res, job)
    json.dumps(payload)  # must be JSON serialisable
    assert payload["final_description"] and payload["reconciliation"] is not None
    assert payload["is_mock_vlm"] is True  # honest flag preserved
    assert "is_valid_structured" in payload["vlm"]


def test_default_behaviour_still_unloads_vlm():
    _, _, _, vlm, events = _run(keep=False)
    assert vlm.unloads == 1
