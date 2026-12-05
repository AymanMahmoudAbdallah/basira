"""In-memory job manager with ONE serialized worker thread.

Basira's GPU pipeline is run one job at a time (YOLO + Qwen share the two T4 GPUs).
Browsers upload a video, receive a job id, then poll status and fetch the result:
no HTTP request stays open during inference.

Jobs live in memory. A backend restart (for example a Kaggle session ending) loses
them, and the API then answers 404 for old ids. The frontend reports that honestly.
"""

from __future__ import annotations

import queue
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.core.logging import get_logger

logger = get_logger("basira.job_manager")

# Real pipeline stages, in order. A stage is only reported complete when the
# pipeline signalled it (see progress_callback in notebook_runner / pipeline_understanding).
STAGE_ORDER: List[str] = [
    "upload_validated",
    "detection_tracking",
    "temporal_events",
    "clip_selection",
    "vlm_analysis",
    "evidence_reconciliation",
    "final_description",
]

STAGE_LABELS: Dict[str, str] = {
    "upload_validated": "Video upload and validation",
    "detection_tracking": "Preprocessing, object detection and tracking",
    "temporal_events": "Temporal event analysis",
    "clip_selection": "Event-adaptive clip selection",
    "vlm_analysis": "Qwen visual understanding and JSON validation",
    "evidence_reconciliation": "Evidence reconciliation",
    "final_description": "Final description generation",
}

QUEUED, RUNNING, COMPLETED, FAILED = "queued", "running", "completed", "failed"


class QueueFullError(RuntimeError):
    """Raised when the pending-job queue is at capacity."""


class JobFailure(Exception):
    """Raise inside a job runner to fail with a safe, user-visible message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Job:
    job_id: str
    video_path: Path
    work_dir: Path
    target_class: str
    params: Dict[str, Any]
    video_info: Dict[str, Any] = field(default_factory=dict)
    status: str = QUEUED
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    stage_states: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    current_stage: Optional[str] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    result: Optional[Dict[str, Any]] = None

    def mark_stage(self, stage: str, state: str) -> None:
        entry = self.stage_states.setdefault(stage, {"started_at": None, "completed_at": None})
        now = time.time()
        if state == "started":
            entry["started_at"] = now
            self.current_stage = stage
        elif state == "completed":
            entry["completed_at"] = now
            if entry["started_at"] is None:
                entry["started_at"] = now
            if self.current_stage == stage:
                self.current_stage = None

    def to_status(self, queue_position: Optional[int] = None) -> Dict[str, Any]:
        stages = []
        for name in STAGE_ORDER:
            st = self.stage_states.get(name)
            if st and st.get("completed_at") is not None:
                state = "completed"
            elif st and st.get("started_at") is not None:
                state = "running"
            else:
                state = "pending"
            stages.append(
                {
                    "id": name,
                    "label": STAGE_LABELS[name],
                    "state": state,
                    "started_at": (st or {}).get("started_at"),
                    "completed_at": (st or {}).get("completed_at"),
                }
            )
        end = self.finished_at or time.time()
        return {
            "job_id": self.job_id,
            "status": self.status,
            "target_class": self.target_class,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_sec": round(end - (self.started_at or self.created_at), 2),
            "queue_position": queue_position,
            "current_stage": self.current_stage,
            "stages": stages,
            "video": self.video_info,
            "error": (
                {"code": self.error_code, "message": self.error_message}
                if self.status == FAILED
                else None
            ),
        }


# runner(job, progress) -> result dict. `progress(stage, state)` records real stage boundaries.
JobRunner = Callable[[Job, Callable[[str, str], None]], Dict[str, Any]]


class JobManager:
    def __init__(
        self,
        runner: JobRunner,
        max_queue: int = 5,
        result_ttl_sec: float = 6 * 3600,
        on_runner_error: Optional[Callable[[BaseException], None]] = None,
    ) -> None:
        self._runner = runner
        self._max_queue = max_queue
        self._result_ttl = result_ttl_sec
        self._on_runner_error = on_runner_error
        self._jobs: Dict[str, Job] = {}
        self._order: "queue.Queue[str]" = queue.Queue()
        self._pending: List[str] = []
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="basira-gpu-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._order.put("")  # wake worker
        if self._thread:
            self._thread.join(timeout=timeout)

    # -- API -------------------------------------------------------------
    def new_job_id(self) -> str:
        return uuid.uuid4().hex

    def submit(self, job: Job) -> Job:
        with self._lock:
            if len(self._pending) >= self._max_queue:
                raise QueueFullError("The analysis queue is full. Try again later.")
            self._jobs[job.job_id] = job
            self._pending.append(job.job_id)
        self._order.put(job.job_id)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def queue_position(self, job_id: str) -> Optional[int]:
        with self._lock:
            if job_id in self._pending:
                return self._pending.index(job_id) + 1
        return None

    def queue_state(self) -> Dict[str, Any]:
        with self._lock:
            running = sum(1 for j in self._jobs.values() if j.status == RUNNING)
            return {
                "queued": len(self._pending),
                "running": running,
                "max_queue": self._max_queue,
                "accepting": len(self._pending) < self._max_queue,
            }

    def purge_expired(self) -> int:
        cutoff = time.time() - self._result_ttl
        removed = 0
        with self._lock:
            for jid in [
                j.job_id
                for j in self._jobs.values()
                if j.finished_at is not None and j.finished_at < cutoff
            ]:
                job = self._jobs.pop(jid)
                shutil.rmtree(job.work_dir, ignore_errors=True)
                removed += 1
        return removed

    # -- worker ----------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._order.get(timeout=1.0)
            except queue.Empty:
                self.purge_expired()
                continue
            if not job_id:
                continue
            with self._lock:
                job = self._jobs.get(job_id)
                if job_id in self._pending:
                    self._pending.remove(job_id)
            if job is None:
                continue
            self._run(job)

    def _run(self, job: Job) -> None:
        job.status = RUNNING
        job.started_at = time.time()
        try:
            job.result = self._runner(job, job.mark_stage)
            job.status = COMPLETED
        except JobFailure as exc:
            job.status, job.error_code, job.error_message = FAILED, exc.code, exc.message
            logger.warning(f"Job {job.job_id} failed: {exc.code}: {exc.message}")
        except Exception as exc:  # unexpected: keep details in the server log only
            logger.exception(f"Job {job.job_id} crashed")
            job.status = FAILED
            job.error_code = "pipeline_error"
            job.error_message = (
                f"The analysis pipeline failed ({type(exc).__name__}). "
                "Details are in the backend log."
            )
            if self._on_runner_error:
                try:
                    self._on_runner_error(exc)
                except Exception:
                    logger.exception("on_runner_error hook failed")
        finally:
            job.finished_at = time.time()
            # The uploaded video is no longer needed once the job ended.
            try:
                job.video_path.unlink(missing_ok=True)
            except OSError:
                logger.warning(f"Could not delete upload for job {job.job_id}")
