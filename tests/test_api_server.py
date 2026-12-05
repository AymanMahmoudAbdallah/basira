"""API contract tests using a STUB pipeline runner.

These verify HTTP behaviour (auth, CORS, validation, job lifecycle, errors, queue).
They do NOT run YOLO or Qwen and say nothing about inference quality.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.api.settings import ApiSettings
from app.workers.job_manager import JobFailure

ORIGIN = "https://user.github.io"
TOKEN = "t" * 32
YAML = Path(__file__).resolve().parents[1] / "models" / "data.yaml"


def make_video(path: Path, frames: int = 12) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(frames):
        img = np.full((48, 64, 3), i * 10 % 255, dtype=np.uint8)
        w.write(img)
    w.release()
    return path


class StubRunner:
    def __init__(self, ready=True, fail=None, delay=0.0):
        self.ready, self.fail, self.delay = ready, fail, delay
        from app.utils.class_mapping import load_configured_class_names

        self._classes = load_configured_class_names(dataset_yaml_path=YAML)
        self.runs = 0
        self.recovered = 0

    def classes(self):
        return self._classes

    def status(self):
        return {"pipeline": "ready" if self.ready else "initializing", "detector": {"status": "verified"},
                "vlm": {"status": "loaded"}, "gpu": {"available": True, "count": 2, "names": ["T4", "T4"]}, "error": None}

    def is_ready(self):
        return self.ready

    def warmup(self):
        pass

    def recover_after_error(self):
        self.recovered += 1

    def shutdown(self):
        pass

    def run(self, job, progress):
        self.runs += 1
        if self.delay:
            time.sleep(self.delay)
        if self.fail == "jobfail":
            raise JobFailure("invalid_video", "bad video")
        if self.fail == "crash":
            raise RuntimeError("secret /kaggle/working/path boom")
        for s in ("detection_tracking", "temporal_events", "clip_selection"):
            progress(s, "started")
            progress(s, "completed")
        progress("vlm_analysis", "started")
        return {"job_id": job.job_id, "final_description": "stub", "target_class": job.target_class}


def client_for(runner, tmp_path, **kw):
    st = ApiSettings(allowed_origins=[ORIGIN], api_token=TOKEN, storage_dir=tmp_path / "s",
                     preload_models=False, max_upload_mb=kw.pop("max_upload_mb", 5), **kw)
    return TestClient(create_app(runner, st))


H = {"Authorization": f"Bearer {TOKEN}"}


def post(c, video, target="Laptop", **extra):
    with open(video, "rb") as f:
        return c.post("/api/analyze", headers=H, files={"video": (video.name, f, "video/mp4")},
                      data={"target_class": target, **extra})


def wait_done(c, job_id, timeout=10):
    t = time.time()
    while time.time() - t < timeout:
        r = c.get(f"/api/jobs/{job_id}", headers=H).json()
        if r["status"] in ("completed", "failed"):
            return r
        time.sleep(0.05)
    raise AssertionError("timeout")


def test_refuses_to_start_without_token(tmp_path):
    with pytest.raises(RuntimeError):
        create_app(StubRunner(), ApiSettings(api_token=None, storage_dir=tmp_path))
    with pytest.raises(RuntimeError):
        create_app(StubRunner(), ApiSettings(api_token="short", storage_dir=tmp_path))


def test_health_public_and_truthful(tmp_path):
    with client_for(StubRunner(ready=False), tmp_path) as c:
        j = c.get("/health").json()
        assert j["backend"] == "running" and j["pipeline_ready"] is False
        assert j["gpu"]["count"] == 2 and "queue" in j
        assert "/kaggle" not in str(j)


def test_auth_required_and_cors(tmp_path):
    with client_for(StubRunner(), tmp_path) as c:
        assert c.get("/api/classes").status_code == 401
        assert c.get("/api/classes", headers={"Authorization": "Bearer wrong"}).status_code == 401
        r = c.get("/api/classes", headers=H)
        assert r.status_code == 200 and r.json()["count"] == 20
        assert r.json()["classes"][8] == {"id": 8, "name": "Laptop"}
        ok = c.options("/api/analyze", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST",
                                               "Access-Control-Request-Headers": "authorization"})
        assert ok.headers.get("access-control-allow-origin") == ORIGIN
        bad = c.options("/api/analyze", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
        assert "access-control-allow-origin" not in bad.headers


def test_full_job_lifecycle_with_stage_evidence(tmp_path):
    v = make_video(tmp_path / "v.mp4")
    runner = StubRunner()
    with client_for(runner, tmp_path) as c:
        r = post(c, v, target="laptop")  # case-insensitive resolve
        assert r.status_code == 202, r.text
        jid = r.json()["job_id"]
        assert c.get(f"/api/jobs/{jid}/result", headers=H).status_code in (409, 200)
        st = wait_done(c, jid)
        assert st["status"] == "completed" and st["target_class"] == "Laptop"
        stages = {s["id"]: s["state"] for s in st["stages"]}
        assert stages["upload_validated"] == "completed"
        assert stages["detection_tracking"] == "completed"
        assert stages["vlm_analysis"] == "running"            # started, never completed by the stub
        assert stages["evidence_reconciliation"] == "pending"  # not faked
        res = c.get(f"/api/jobs/{jid}/result", headers=H)
        assert res.status_code == 200 and res.json()["final_description"] == "stub"
        # upload deleted after the job
        assert not list((tmp_path / "s" / "api_jobs" / jid).glob("*.mp4"))


def test_validation_errors(tmp_path):
    v = make_video(tmp_path / "v.mp4")
    with client_for(StubRunner(), tmp_path) as c:
        assert post(c, v, target="Spaceship").status_code == 422
        assert post(c, v, target="Laptop", language="fr").status_code == 422
        assert post(c, v, target="Laptop", max_vlm_frames="999").status_code == 422
        with open(v, "rb") as f:   # missing target_class
            assert c.post("/api/analyze", headers=H, files={"video": ("v.mp4", f, "video/mp4")}).status_code == 422
        bad = tmp_path / "x.txt"; bad.write_text("hi")
        r = post(c, bad)
        assert r.status_code == 415 and r.json()["error"]["code"] == "invalid_video"
        junk = tmp_path / "junk.mp4"; junk.write_bytes(b"not a video" * 100)
        assert post(c, junk).status_code == 422
        empty = tmp_path / "e.mp4"; empty.write_bytes(b"")
        assert post(c, empty).status_code == 422
        assert c.post("/api/analyze", files={"video": ("v.mp4", b"x", "video/mp4")}, data={"target_class": "Laptop"}).status_code == 401


def test_upload_size_limit(tmp_path):
    big = tmp_path / "big.mp4"
    big.write_bytes(b"\0" * (2 * 1024 * 1024))
    with client_for(StubRunner(), tmp_path, max_upload_mb=1) as c:
        r = post(c, big)
        assert r.status_code == 413


def test_not_ready_returns_503(tmp_path):
    v = make_video(tmp_path / "v.mp4")
    with client_for(StubRunner(ready=False), tmp_path) as c:
        r = post(c, v)
        assert r.status_code == 503 and r.json()["error"]["code"] == "backend_not_ready"


def test_unknown_job_and_failures_have_safe_messages(tmp_path):
    v = make_video(tmp_path / "v.mp4")
    with client_for(StubRunner(), tmp_path) as c:
        assert c.get("/api/jobs/nope", headers=H).status_code == 404
        assert c.get("/api/jobs/nope/result", headers=H).status_code == 404
    runner = StubRunner(fail="crash")
    with client_for(runner, tmp_path) as c:
        jid = post(c, v).json()["job_id"]
        st = wait_done(c, jid)
        assert st["status"] == "failed" and "/kaggle" not in str(st) and "secret" not in str(st)
        r = c.get(f"/api/jobs/{jid}/result", headers=H)
        assert r.status_code == 422 and "secret" not in r.text
        assert runner.recovered == 1
    with client_for(StubRunner(fail="jobfail"), tmp_path) as c:
        st = wait_done(c, post(c, v).json()["job_id"])
        assert st["error"]["code"] == "invalid_video"


def test_queue_full_and_serialized_worker(tmp_path):
    v = make_video(tmp_path / "v.mp4")
    runner = StubRunner(delay=0.4)
    with client_for(runner, tmp_path, max_queue=1) as c:
        a = post(c, v); assert a.status_code == 202
        time.sleep(0.15)             # worker picks up job A
        b = post(c, v); assert b.status_code == 202
        assert b.json()["queue_position"] == 1
        r = post(c, v)               # queue (1 pending) is full
        assert r.status_code == 429 and r.json()["error"]["code"] == "queue_full"
        wait_done(c, b.json()["job_id"])
        assert runner.runs == 2
