"""SQLite WAL Object Memory Store & Service (Reused from `basira_phase3_step2.ipynb` Cell 7B)."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.core.config import BasiraConfig


@dataclass
class ObjectMemoryRecord:
    object_uid: str
    camera_id: str
    session_id: str
    track_id: int
    class_id: int
    class_name: str
    status: str
    first_seen_ts: float
    last_seen_ts: float
    first_frame_id: int
    last_frame_id: int
    total_observations: int = 1
    recovery_count: int = 0
    peak_confidence: float = 0.0
    last_bbox_norm: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    last_center_norm: List[float] = field(default_factory=lambda: [0.0, 0.0])
    best_frame_ref_id: Optional[str] = None
    vlm_caption: Optional[str] = None
    vlm_updated_ts: Optional[float] = None


@dataclass
class ObservationRecord:
    object_uid: str
    camera_id: str
    frame_id: int
    timestamp_utc: float
    confidence: float
    bbox_norm: List[float]
    center_norm: List[float]
    lifecycle_state: str
    detection_source: str = "yolo"


@dataclass
class LifecycleEvent:
    event_id: str
    event_type: str
    object_uid: str
    camera_id: str
    class_name: str
    track_id: int
    frame_id: int
    timestamp_utc: float
    confidence: float
    bbox_norm: List[float]
    frame_ref_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameReference:
    frame_ref_id: str
    camera_id: str
    session_id: str
    frame_id: int
    timestamp_utc: float
    width: int
    height: int
    storage_path: Optional[str]
    bytes_size: int
    reason: str
    object_uids_present: List[str] = field(default_factory=list)
    pinned: bool = False


@dataclass
class ClipSelectionBundle:
    query_reason: str
    object_uid: Optional[str]
    class_name: Optional[str]
    time_window_sec: float
    selected_keyframes: List[Dict[str, Any]] = field(default_factory=list)
    recent_events: List[Dict[str, Any]] = field(default_factory=list)


class MemoryStore:
    """Thread-safe SQLite WAL persistence layer reused from notebook Cell 7B."""

    def __init__(self, db_path: Path, frames_dir: Path) -> None:
        self.db_path = Path(db_path)
        self.frames_dir = Path(frames_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.execute("PRAGMA busy_timeout=5000;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS frame_refs (
                    frame_ref_id TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    timestamp_utc REAL NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    storage_path TEXT,
                    bytes_size INTEGER NOT NULL DEFAULT 0,
                    reason TEXT NOT NULL,
                    object_uids_json TEXT NOT NULL DEFAULT '[]',
                    pinned INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS objects (
                    object_uid TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    class_id INTEGER NOT NULL,
                    class_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    first_seen_ts REAL NOT NULL,
                    last_seen_ts REAL NOT NULL,
                    first_frame_id INTEGER NOT NULL,
                    last_frame_id INTEGER NOT NULL,
                    total_observations INTEGER NOT NULL DEFAULT 1,
                    recovery_count INTEGER NOT NULL DEFAULT 0,
                    peak_confidence REAL NOT NULL DEFAULT 0.0,
                    last_bbox_json TEXT NOT NULL,
                    last_center_json TEXT NOT NULL,
                    best_frame_ref_id TEXT REFERENCES frame_refs(frame_ref_id) ON DELETE SET NULL,
                    vlm_caption TEXT,
                    vlm_updated_ts REAL
                );

                CREATE TABLE IF NOT EXISTS observations (
                    obs_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    object_uid TEXT NOT NULL REFERENCES objects(object_uid) ON DELETE CASCADE,
                    camera_id TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    timestamp_utc REAL NOT NULL,
                    confidence REAL NOT NULL,
                    bbox_json TEXT NOT NULL,
                    center_json TEXT NOT NULL,
                    lifecycle_state TEXT NOT NULL,
                    detection_source TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    object_uid TEXT NOT NULL REFERENCES objects(object_uid) ON DELETE CASCADE,
                    camera_id TEXT NOT NULL,
                    class_name TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    frame_id INTEGER NOT NULL,
                    timestamp_utc REAL NOT NULL,
                    confidence REAL NOT NULL,
                    bbox_json TEXT NOT NULL,
                    frame_ref_id TEXT REFERENCES frame_refs(frame_ref_id) ON DELETE SET NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_objects_cam_status ON objects(camera_id, status);
                CREATE INDEX IF NOT EXISTS idx_objects_last_seen ON objects(last_seen_ts DESC);
                CREATE INDEX IF NOT EXISTS idx_events_obj_ts ON events(object_uid, timestamp_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_events_cam_type_ts ON events(camera_id, event_type, timestamp_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_obs_obj_ts ON observations(object_uid, timestamp_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_frames_cam_ts ON frame_refs(camera_id, timestamp_utc DESC);
                """
            )
            self._conn.commit()

    @contextmanager
    def transaction(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def upsert_object(self, rec: ObjectMemoryRecord, conn: Optional[sqlite3.Connection] = None) -> None:
        sql = """
            INSERT INTO objects (
                object_uid, camera_id, session_id, track_id, class_id, class_name, status,
                first_seen_ts, last_seen_ts, first_frame_id, last_frame_id,
                total_observations, recovery_count, peak_confidence,
                last_bbox_json, last_center_json, best_frame_ref_id, vlm_caption, vlm_updated_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(object_uid) DO UPDATE SET
                status = excluded.status,
                last_seen_ts = MAX(objects.last_seen_ts, excluded.last_seen_ts),
                last_frame_id = MAX(objects.last_frame_id, excluded.last_frame_id),
                total_observations = MAX(objects.total_observations, excluded.total_observations),
                recovery_count = MAX(objects.recovery_count, excluded.recovery_count),
                peak_confidence = MAX(objects.peak_confidence, excluded.peak_confidence),
                last_bbox_json = excluded.last_bbox_json,
                last_center_json = excluded.last_center_json,
                best_frame_ref_id = COALESCE(excluded.best_frame_ref_id, objects.best_frame_ref_id)
        """
        params = (
            rec.object_uid, rec.camera_id, rec.session_id, int(rec.track_id), int(rec.class_id),
            rec.class_name, rec.status, float(rec.first_seen_ts), float(rec.last_seen_ts),
            int(rec.first_frame_id), int(rec.last_frame_id), int(rec.total_observations),
            int(rec.recovery_count), float(rec.peak_confidence), json.dumps(rec.last_bbox_norm),
            json.dumps(rec.last_center_norm), rec.best_frame_ref_id, rec.vlm_caption, rec.vlm_updated_ts,
        )
        if conn is not None:
            conn.execute(sql, params)
        else:
            with self.transaction() as c:
                c.execute(sql, params)

    def insert_observation(self, obs: ObservationRecord, conn: Optional[sqlite3.Connection] = None) -> None:
        sql = """
            INSERT INTO observations (
                object_uid, camera_id, frame_id, timestamp_utc, confidence,
                bbox_json, center_json, lifecycle_state, detection_source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            obs.object_uid, obs.camera_id, int(obs.frame_id), float(obs.timestamp_utc),
            float(obs.confidence), json.dumps(obs.bbox_norm), json.dumps(obs.center_norm),
            obs.lifecycle_state, obs.detection_source,
        )
        if conn is not None:
            conn.execute(sql, params)
        else:
            with self.transaction() as c:
                c.execute(sql, params)

    def insert_event(self, evt: LifecycleEvent, conn: Optional[sqlite3.Connection] = None) -> None:
        sql = """
            INSERT OR IGNORE INTO events (
                event_id, event_type, object_uid, camera_id, class_name, track_id,
                frame_id, timestamp_utc, confidence, bbox_json, frame_ref_id, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            evt.event_id, evt.event_type, evt.object_uid, evt.camera_id, evt.class_name,
            int(evt.track_id), int(evt.frame_id), float(evt.timestamp_utc), float(evt.confidence),
            json.dumps(evt.bbox_norm), evt.frame_ref_id, json.dumps(evt.metadata),
        )
        if conn is not None:
            conn.execute(sql, params)
        else:
            with self.transaction() as c:
                c.execute(sql, params)

    def list_objects(self, camera_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM objects"
        params: List[Any] = []
        if camera_id:
            sql += " WHERE camera_id = ?"
            params.append(camera_id)
        sql += " ORDER BY first_seen_ts ASC LIMIT ?"
        params.append(int(max(1, limit)))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [
                {
                    "object_uid": r["object_uid"],
                    "camera_id": r["camera_id"],
                    "session_id": r["session_id"],
                    "track_id": r["track_id"],
                    "class_id": r["class_id"],
                    "class_name": r["class_name"],
                    "status": r["status"],
                    "first_seen_ts": r["first_seen_ts"],
                    "last_seen_ts": r["last_seen_ts"],
                    "total_observations": r["total_observations"],
                    "peak_confidence": r["peak_confidence"],
                }
                for r in rows
            ]

    def list_events(self, camera_id: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM events"
        params: List[Any] = []
        if camera_id:
            sql += " WHERE camera_id = ?"
            params.append(camera_id)
        sql += " ORDER BY timestamp_utc ASC LIMIT ?"
        params.append(int(max(1, limit)))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [
                {
                    "event_id": r["event_id"],
                    "event_type": r["event_type"],
                    "object_uid": r["object_uid"],
                    "camera_id": r["camera_id"],
                    "class_name": r["class_name"],
                    "track_id": r["track_id"],
                    "frame_id": r["frame_id"],
                    "timestamp_utc": r["timestamp_utc"],
                    "confidence": r["confidence"],
                    "bbox_norm": json.loads(r["bbox_json"]),
                    "metadata": json.loads(r["metadata_json"]),
                }
                for r in rows
            ]

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            journal = self._conn.execute("PRAGMA journal_mode;").fetchone()[0]
            obj_cnt = self._conn.execute("SELECT COUNT(*) FROM objects").fetchone()[0]
            evt_cnt = self._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            obs_cnt = self._conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        return {
            "db_path": str(self.db_path),
            "journal_mode": journal,
            "objects_count": int(obj_cnt),
            "events_count": int(evt_cnt),
            "observations_count": int(obs_cnt),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class ObjectMemoryService:
    """Facade coordinating SQLite WAL MemoryStore reused from notebook Cell 7B."""

    def __init__(self, config: BasiraConfig) -> None:
        self.config = config
        self.enabled = bool(config.enable_object_memory)
        self.db_path = config.storage_dir / config.memory_db_filename
        self.frames_dir = config.storage_dir / config.memory_frames_dirname
        self.store = MemoryStore(self.db_path, self.frames_dir)
        self.handoff_ms_history: deque = deque(maxlen=500)
        self.dropped_packets: Dict[str, int] = {"routine": 0, "lifecycle": 0}
        self.worker_errors: int = 0

    def close(self) -> None:
        self.store.close()
