"""Basira HTTP API (FastAPI).

Endpoints
  GET  /health                     backend, model, GPU and queue state (no secrets, no auth)
  GET  /api/classes                configured YOLO class mapping            (auth)
  POST /api/analyze                multipart: video, target_class, ...      (auth)
  GET  /api/jobs/{job_id}          real job state and stage evidence        (auth)
  GET  /api/jobs/{job_id}/result   final validated result                   (auth)

Authentication is `Authorization: Bearer <BASIRA_API_TOKEN>`. CORS is restricted to
BASIRA_ALLOWED_ORIGINS (the GitHub Pages origin). No wildcard is accepted.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.security import make_auth_dependency, token_is_acceptable
from app.api.settings import ApiSettings
from app.core.config import BasiraConfig
from app.core.logging import get_logger
from app.services.chunk_uploads import ChunkStore, ChunkUploadError
from app.services.video_upload import VideoValidationError, sanitize_filename, validate_and_store_video_stream
from app.utils.class_mapping import resolve_target_class
from app.workers.job_manager import COMPLETED, FAILED, Job, JobManager, QueueFullError

logger = get_logger("basira.api")

API_VERSION = "1.0.0"
ALLOWED_LANGUAGES = ("en", "ar")
MAX_FRAMES_LIMIT = 24


class PipelineLike(Protocol):
    def classes(self) -> Dict[int, str]: ...
    def status(self) -> Dict[str, Any]: ...
    def is_ready(self) -> bool: ...
    def warmup(self) -> None: ...
    def run(self, job: Job, progress: Any) -> Dict[str, Any]: ...
    def recover_after_error(self) -> None: ...
    def shutdown(self) -> None: ...


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def _num(name: str, raw: Optional[float], lo: float, hi: float) -> Optional[float]:
    if raw is None:
        return None
    if not (lo <= raw <= hi):
        raise HTTPException(status_code=422, detail=f"{name} must be between {lo} and {hi}.")
    return raw


def create_app(pipeline: PipelineLike, settings: Optional[ApiSettings] = None) -> FastAPI:
    import threading
    from contextlib import asynccontextmanager

    st = settings or ApiSettings.from_env()
    if not st.allow_no_auth and not token_is_acceptable(st.api_token):
        raise RuntimeError(
            "BASIRA_API_TOKEN is missing or shorter than 16 characters. "
            "Set a strong token (the notebook generates one) or BASIRA_ALLOW_NO_AUTH=true for local dev only."
        )

    upload_cfg = BasiraConfig(
        storage_dir=st.storage_dir,
        max_video_size_mb=st.max_upload_mb,
        allow_mock_fallback=False,
    )
    upload_cfg.ensure_directories()
    jobs_root = (st.storage_dir / "api_jobs").resolve()
    jobs_root.mkdir(parents=True, exist_ok=True)

    manager = JobManager(
        runner=pipeline.run,
        max_queue=st.max_queue,
        result_ttl_sec=st.result_ttl_sec,
        on_runner_error=lambda exc: pipeline.recover_after_error(),
    )

    chunk_mb = int(os.environ.get("BASIRA_CHUNK_MB", "4"))
    chunk_store = ChunkStore(st.storage_dir / "chunk_uploads", chunk_size=chunk_mb * 1024 * 1024)

    def _enqueue(record, canonical: str, params: Dict[str, Any]) -> Any:
        job_id = manager.new_job_id()
        work_dir = jobs_root / job_id
        work_dir.mkdir(parents=True, exist_ok=True)
        stored = Path(record.stored_path)
        video_path = work_dir / stored.name
        shutil.move(str(stored), str(video_path))
        shutil.rmtree(stored.parent, ignore_errors=True)
        md = record.metadata
        job = Job(
            job_id=job_id,
            video_path=video_path,
            work_dir=work_dir,
            target_class=canonical,
            params=params,
            video_info={
                "filename": md.filename,
                "size_bytes": md.file_size_bytes,
                "duration_sec": md.duration_sec,
                "fps": md.fps,
                "width": md.width,
                "height": md.height,
            },
        )
        job.mark_stage("upload_validated", "completed")
        try:
            manager.submit(job)
        except QueueFullError as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            return _error(429, "queue_full", str(exc))
        return {"job_id": job_id, "status": job.status, "queue_position": manager.queue_position(job_id)}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager.start()
        if st.preload_models:
            threading.Thread(target=pipeline.warmup, name="basira-warmup", daemon=True).start()
        yield
        manager.stop()
        pipeline.shutdown()

    app = FastAPI(title="Basira Video Understanding API", version=API_VERSION, lifespan=lifespan)
    if st.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=st.allowed_origins,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
            allow_credentials=False,
            max_age=600,
        )
    auth = make_auth_dependency(st.api_token, st.allow_no_auth)

    @app.middleware("http")
    async def _limit_body(request: Request, call_next):
        if request.method == "POST" and request.url.path == "/api/analyze":
            cl = request.headers.get("content-length")
            limit = st.max_upload_mb * 1024 * 1024 + 1024 * 1024  # multipart overhead allowance
            if cl and cl.isdigit() and int(cl) > limit:
                return _error(413, "upload_too_large", f"Video exceeds the {st.max_upload_mb} MB upload limit.")
        return await call_next(request)

    @app.get("/health")
    def health() -> Dict[str, Any]:
        s = pipeline.status()
        ready = pipeline.is_ready()
        return {
            "status": "ok",
            "backend": "running",
            "version": API_VERSION,
            "pipeline_ready": ready,
            "pipeline_state": s.get("pipeline"),
            "models": {"detector": s.get("detector"), "vlm": s.get("vlm")},
            "gpu": s.get("gpu"),
            "queue": manager.queue_state(),
            "limits": {"max_upload_mb": st.max_upload_mb, "allowed_extensions": list(upload_cfg.allowed_video_extensions)},
            "init_error": s.get("error"),
        }

    @app.get("/api/classes", dependencies=[Depends(auth)])
    def classes() -> Dict[str, Any]:
        mapping = pipeline.classes()
        return {
            "count": len(mapping),
            "classes": [{"id": int(k), "name": str(v)} for k, v in sorted(mapping.items())],
        }

    @app.post("/api/analyze", dependencies=[Depends(auth)], status_code=202)
    def analyze(
        video: UploadFile = File(...),
        target_class: str = Form(...),
        language: str = Form("en"),
        sampling_fps: Optional[float] = Form(None),
        max_vlm_frames: Optional[int] = Form(None),
        conf_threshold: Optional[float] = Form(None),
    ):
        if not pipeline.is_ready():
            return _error(503, "backend_not_ready", "The AI models are not initialized yet. Try again shortly.")
        if not manager.queue_state()["accepting"]:
            return _error(429, "queue_full", "The analysis queue is full. Try again later.")
        lang = (language or "en").strip().lower()
        if lang not in ALLOWED_LANGUAGES:
            raise HTTPException(status_code=422, detail=f"language must be one of {list(ALLOWED_LANGUAGES)}.")
        if not target_class or not target_class.strip():
            raise HTTPException(status_code=422, detail="target_class is required.")
        try:
            _, canonical = resolve_target_class(target_class, pipeline.classes())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        params: Dict[str, Any] = {"language": lang}
        fps = _num("sampling_fps", sampling_fps, 0.5, 5.0)
        if fps is not None:
            params["sampling_fps"] = fps
        conf = _num("conf_threshold", conf_threshold, 0.05, 0.95)
        if conf is not None:
            params["conf_threshold"] = conf
        if max_vlm_frames is not None:
            if not (4 <= max_vlm_frames <= MAX_FRAMES_LIMIT):
                raise HTTPException(status_code=422, detail=f"max_vlm_frames must be between 4 and {MAX_FRAMES_LIMIT}.")
            params["max_vlm_frames"] = int(max_vlm_frames)

        try:
            record = validate_and_store_video_stream(
                file_stream=video.file,
                original_filename=video.filename or "upload.mp4",
                target_class=canonical,
                config=upload_cfg,
                description_language=lang,
            )
        except VideoValidationError as exc:
            msg = str(exc)
            code = 413 if "maximum allowed size" in msg else 415 if "Unsupported video format" in msg else 422
            return _error(code, "invalid_video", msg)

        return _enqueue(record, canonical, params)

    # ---- chunked upload: one short request per chunk, so a long video survives a tunnel ----
    def _chunk_params(language: str, sampling_fps, max_vlm_frames, conf_threshold) -> Dict[str, Any]:
        lang = (language or "en").strip().lower()
        if lang not in ALLOWED_LANGUAGES:
            raise HTTPException(status_code=422, detail=f"language must be one of {list(ALLOWED_LANGUAGES)}.")
        params: Dict[str, Any] = {"language": lang}
        fps = _num("sampling_fps", sampling_fps, 0.5, 5.0)
        if fps is not None:
            params["sampling_fps"] = fps
        conf = _num("conf_threshold", conf_threshold, 0.05, 0.95)
        if conf is not None:
            params["conf_threshold"] = conf
        if max_vlm_frames is not None:
            if not (4 <= max_vlm_frames <= MAX_FRAMES_LIMIT):
                raise HTTPException(status_code=422, detail=f"max_vlm_frames must be between 4 and {MAX_FRAMES_LIMIT}.")
            params["max_vlm_frames"] = int(max_vlm_frames)
        return params

    @app.post("/api/analyze/chunked", dependencies=[Depends(auth)])
    def analyze_chunked_init(
        filename: str = Form(...),
        size_bytes: int = Form(...),
        target_class: str = Form(...),
        language: str = Form("en"),
        sampling_fps: Optional[float] = Form(None),
        max_vlm_frames: Optional[int] = Form(None),
        conf_threshold: Optional[float] = Form(None),
    ):
        if not pipeline.is_ready():
            return _error(503, "backend_not_ready", "The AI models are not initialized yet. Try again shortly.")
        if not manager.queue_state()["accepting"]:
            return _error(429, "queue_full", "The analysis queue is full. Try again later.")
        if not target_class or not target_class.strip():
            raise HTTPException(status_code=422, detail="target_class is required.")
        try:
            _, canonical = resolve_target_class(target_class, pipeline.classes())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        ext = Path(sanitize_filename(filename or "upload.mp4")).suffix.lower()
        if ext not in upload_cfg.allowed_video_extensions:
            allowed = ", ".join(upload_cfg.allowed_video_extensions)
            return _error(415, "invalid_video", f"Unsupported video format '{ext}'. Allowed formats: {allowed}.")
        limit = st.max_upload_mb * 1024 * 1024
        if size_bytes <= 0 or size_bytes > limit:
            return _error(413, "upload_too_large", f"Video exceeds the {st.max_upload_mb} MB upload limit.")
        params = _chunk_params(language, sampling_fps, max_vlm_frames, conf_threshold)
        item = chunk_store.create(filename, int(size_bytes), canonical, params)
        return item.to_public()

    @app.put("/api/analyze/chunked/{upload_id}/{index}", dependencies=[Depends(auth)])
    async def analyze_chunked_put(upload_id: str, index: int, request: Request):
        body = await request.body()
        if not body:
            return _error(400, "empty_chunk", "The chunk body was empty.")
        if len(body) > chunk_store.chunk_size + 4096:
            return _error(413, "chunk_too_large", "Chunk is larger than the negotiated chunk size.")
        try:
            item = chunk_store.put_chunk(upload_id, index, body)
        except ChunkUploadError as exc:
            status = 404 if exc.code == "unknown_upload" else 409
            return _error(status, exc.code, exc.message)
        return item.to_public()

    @app.post("/api/analyze/chunked/{upload_id}/complete", dependencies=[Depends(auth)], status_code=202)
    def analyze_chunked_complete(upload_id: str):
        try:
            item = chunk_store.get(upload_id)
            assembled = chunk_store.assemble(upload_id)
        except ChunkUploadError as exc:
            status = 404 if exc.code == "unknown_upload" else 409
            return _error(status, exc.code, exc.message)
        try:
            with assembled.open("rb") as stream:
                record = validate_and_store_video_stream(
                    file_stream=stream,
                    original_filename=item.filename,
                    target_class=item.target_class,
                    config=upload_cfg,
                    description_language=str(item.params.get("language", "en")),
                )
        except VideoValidationError as exc:
            chunk_store.discard(upload_id)
            msg = str(exc)
            code = 413 if "maximum allowed size" in msg else 415 if "Unsupported video format" in msg else 422
            return _error(code, "invalid_video", msg)
        finally:
            pass
        try:
            return _enqueue(record, item.target_class, item.params)
        finally:
            chunk_store.discard(upload_id)

    @app.delete("/api/analyze/chunked/{upload_id}", dependencies=[Depends(auth)])
    def analyze_chunked_cancel(upload_id: str):
        chunk_store.discard(upload_id)
        return {"cancelled": True, "upload_id": upload_id}

    def _get_job(job_id: str) -> Job:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job id. It may have expired or the backend restarted.")
        return job

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(auth)])
    def job_status(job_id: str) -> Dict[str, Any]:
        job = _get_job(job_id)
        return job.to_status(queue_position=manager.queue_position(job_id))

    @app.get("/api/jobs/{job_id}/result", dependencies=[Depends(auth)])
    def job_result(job_id: str):
        job = _get_job(job_id)
        if job.status == COMPLETED and job.result is not None:
            return job.result
        if job.status == FAILED:
            return _error(422, job.error_code or "job_failed", job.error_message or "The job failed.")
        return _error(409, "not_ready", f"Job is {job.status}; the result is not available yet.")

    return app
