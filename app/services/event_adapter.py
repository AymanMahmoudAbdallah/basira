"""Event Intelligence & Async Persistence Adapter (Reused & adapted from notebook Cell 7D).

Preserves `EventDetector`, `EventRules`, and `EventPipeline` from `basira_phase3_step2.ipynb`,
adapting `submit()` to pass preserved video timestamps (`timestamp_sec`) for offline video jobs.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.services.memory_store import (
    LifecycleEvent,
    ObjectMemoryRecord,
    ObjectMemoryService,
    ObservationRecord,
)

EVT_APPEARED = "OBJECT_APPEARED"
EVT_MOVED = "OBJECT_MOVED"
EVT_DISAPPEARED = "OBJECT_DISAPPEARED"
EVT_LEFT_FRAME = "OBJECT_LEFT_FRAME"
EVT_TEMP_LOST = "OBJECT_TEMPORARILY_LOST"
EVT_REAPPEARED = "OBJECT_REAPPEARED"
EVT_REENTERED = "OBJECT_REENTERED_FRAME"


@dataclass
class EventRules:
    missing_min_frames: int = 2
    moved_norm_thresh: float = 0.15
    edge_margin_norm: float = 0.04
    exit_min_outward_speed: float = 0.002
    occlusion_overlap_thresh: float = 0.10
    low_conf_thresh: float = 0.55
    reentry_link_window_sec: float = 60.0
    velocity_ema: float = 0.5

    @classmethod
    def from_config(cls, cfg: Any) -> "EventRules":
        return cls(
            missing_min_frames=int(getattr(cfg, "missing_event_min_frames", 2)),
            moved_norm_thresh=float(getattr(cfg, "moved_event_norm_thresh", 0.15)),
        )


@dataclass
class _ObjState:
    object_uid: str
    track_id: int
    camera_id: str
    session_id: str
    class_id: int
    class_name: str
    first_ts: float
    first_frame: int
    last_ts: float
    last_frame: int
    last_conf: float
    last_bbox: List[float]
    last_center: List[float]
    anchor_center: List[float]
    velocity: Tuple[float, float] = (0.0, 0.0)
    obs_count: int = 1
    peak_conf: float = 0.0
    recovery_count: int = 0
    conf_hist: deque = field(default_factory=lambda: deque(maxlen=5))
    state: str = "visible"
    lost_ts: Optional[float] = None
    lost_frame: Optional[int] = None
    exit_edge: Optional[str] = None
    last_observation_ts: float = -1.0
    anchor_ts: float = 0.0


def _iou_cover(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area_a


class EventDetector:
    """Reused from `basira_phase3_step2.ipynb` Cell 7D."""

    def __init__(self, rules: Optional[EventRules] = None) -> None:
        self.rules = rules or EventRules()
        self._states: Dict[str, _ObjState] = {}
        self._recent_exits: Dict[str, deque] = {}

    @staticmethod
    def _make_event(
        st: _ObjState,
        etype: str,
        frame_id: int,
        ts: float,
        conf: float,
        bbox: List[float],
        meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "event_id": uuid.uuid4().hex,
            "event_type": etype,
            "object_uid": st.object_uid,
            "camera_id": st.camera_id,
            "session_id": st.session_id,
            "class_id": st.class_id,
            "class_name": st.class_name,
            "track_id": st.track_id,
            "frame_id": int(frame_id),
            "timestamp_sec": float(ts),
            "timestamp_utc": float(ts),
            "confidence": float(conf),
            "bbox_norm": [float(v) for v in bbox],
            "metadata": meta,
        }

    def _touching_edges(self, bbox: List[float]) -> List[str]:
        m = self.rules.edge_margin_norm
        edges = []
        if bbox[0] <= m:
            edges.append("left")
        if bbox[2] >= 1.0 - m:
            edges.append("right")
        if bbox[1] <= m:
            edges.append("top")
        if bbox[3] >= 1.0 - m:
            edges.append("bottom")
        return edges

    def _exit_assessment(self, st: _ObjState) -> Tuple[Optional[str], str]:
        edges = self._touching_edges(st.last_bbox)
        if not edges:
            return None, "not_at_frame_edge"
        vx, vy = st.velocity
        eps = self.rules.exit_min_outward_speed
        outward = {"left": -vx > eps, "right": vx > eps, "top": -vy > eps, "bottom": vy > eps}
        moving_out = [e for e in edges if outward[e]]
        if moving_out:
            return moving_out[0], "edge_contact_and_outward_velocity"
        if st.obs_count < 2:
            return edges[0], "edge_contact_velocity_unknown"
        return None, "edge_adjacent_but_not_moving_outward"

    def _loss_cause_hint(self, st: _ObjState, visible_boxes: Dict[str, List[float]]) -> Dict[str, Any]:
        for uid, box in visible_boxes.items():
            if uid == st.object_uid:
                continue
            cover = _iou_cover(st.last_bbox, box)
            if cover >= self.rules.occlusion_overlap_thresh:
                return {"cause_hint": "possible_occlusion", "occluder_uid": uid, "overlap": round(cover, 3)}
        hist = list(st.conf_hist)
        if st.last_conf < self.rules.low_conf_thresh or (len(hist) >= 3 and hist[-1] < hist[0] - 0.15):
            return {"cause_hint": "possible_detection_failure", "last_conf": round(st.last_conf, 3)}
        return {"cause_hint": "unknown"}

    def process(self, meta: Dict[str, Any], now: Optional[float] = None) -> List[Dict[str, Any]]:
        ts = float(meta.get("timestamp_sec", 0.0) if now is None else now)
        camera_id = str(meta["camera_id"])
        session_id = str(meta.get("session_id", ""))
        frame_id = int(meta["frame_id"])
        events: List[Dict[str, Any]] = []
        lifecycle = meta.get("track_lifecycle", {}) or {}
        lost_ids = set(int(t) for t in lifecycle.get("lost_ids", []))

        visible_now: Dict[str, Dict[str, Any]] = {}
        for det in meta.get("detections", []):
            if det.get("tracking_status") != "tracked" or det.get("lifecycle_state") == "untracked":
                continue
            visible_now[det["object_uid"]] = det

        visible_boxes = {uid: d["bbox_norm"] for uid, d in visible_now.items()}

        for uid, det in visible_now.items():
            bbox = list(det["bbox_norm"])
            center = list(det["center_norm"])
            conf = float(det["confidence"])
            st = self._states.get(uid)

            if st is None:
                st = _ObjState(
                    object_uid=uid,
                    track_id=int(det["track_id"]),
                    camera_id=camera_id,
                    session_id=session_id,
                    class_id=int(det.get("class_id", meta.get("target_class_id", -1))),
                    class_name=str(det.get("class_name", meta.get("target", "object"))),
                    first_ts=ts,
                    first_frame=frame_id,
                    last_ts=ts,
                    last_frame=frame_id,
                    last_conf=conf,
                    last_bbox=bbox,
                    last_center=center,
                    anchor_center=center,
                    peak_conf=conf,
                    anchor_ts=ts,
                )
                st.conf_hist.append(conf)
                self._states[uid] = st
                edges = self._touching_edges(bbox)
                emeta: Dict[str, Any] = {
                    "current_position": center,
                    "previous_position": None,
                    "duration": None,
                    "entered_at_edge": edges,
                }
                etype = EVT_APPEARED
                link = self._match_recent_exit(camera_id, st.class_name, ts) if edges else None
                if link is not None:
                    etype = EVT_REENTERED
                    emeta.update({
                        "identity_link": "heuristic_unverified",
                        "candidate_prior_object_uid": link[1],
                        "seconds_since_exit": round(ts - link[0], 3),
                    })
                events.append(self._make_event(st, etype, frame_id, ts, conf, bbox, emeta))
                continue

            gap_frames = max(1, frame_id - st.last_frame)
            vx_new = (center[0] - st.last_center[0]) / gap_frames
            vy_new = (center[1] - st.last_center[1]) / gap_frames
            a = self.rules.velocity_ema
            st.velocity = (a * st.velocity[0] + (1 - a) * vx_new, a * st.velocity[1] + (1 - a) * vy_new)

            prev_state = st.state
            if prev_state in ("temporarily_lost", "disappeared"):
                st.recovery_count += 1
                events.append(self._make_event(st, EVT_REAPPEARED, frame_id, ts, conf, bbox, {
                    "previous_position": st.last_center,
                    "current_position": center,
                    "duration": round(ts - (st.lost_ts or ts), 3),
                    "frames_absent": frame_id - (st.lost_frame or frame_id),
                }))
                st.anchor_center = center
                st.anchor_ts = ts
            elif prev_state == "left_frame":
                st.recovery_count += 1
                events.append(self._make_event(st, EVT_REENTERED, frame_id, ts, conf, bbox, {
                    "previous_position": st.last_center,
                    "current_position": center,
                    "duration": round(ts - (st.lost_ts or ts), 3),
                    "exit_edge": st.exit_edge,
                    "entered_at_edge": self._touching_edges(bbox),
                    "identity_link": "tracker_recovered_same_track_id",
                }))
                st.anchor_center = center
                st.anchor_ts = ts
                self._drop_recent_exit(camera_id, uid)

            st.state = "visible"
            st.lost_ts = st.lost_frame = None
            st.exit_edge = None
            st.last_ts, st.last_frame, st.last_conf = ts, frame_id, conf
            st.last_bbox, st.last_center = bbox, center
            st.obs_count += 1
            st.peak_conf = max(st.peak_conf, conf)
            st.conf_hist.append(conf)

            dx, dy = center[0] - st.anchor_center[0], center[1] - st.anchor_center[1]
            shift = (dx * dx + dy * dy) ** 0.5
            if shift >= self.rules.moved_norm_thresh:
                events.append(self._make_event(st, EVT_MOVED, frame_id, ts, conf, bbox, {
                    "previous_position": st.anchor_center,
                    "current_position": center,
                    "displacement_norm": round(shift, 4),
                    "duration": round(ts - st.anchor_ts, 3),
                }))
                st.anchor_center = center
                st.anchor_ts = ts

        for uid, st in self._states.items():
            if uid in visible_now or st.camera_id != camera_id or st.session_id != session_id:
                continue
            gap = frame_id - st.last_frame
            tid_lost_by_tracker = st.track_id in lost_ids

            if st.state in ("visible", "lost_pending"):
                if gap < self.rules.missing_min_frames and not tid_lost_by_tracker:
                    st.state = "lost_pending"
                    continue
                edge, basis = self._exit_assessment(st)
                st.lost_ts, st.lost_frame = ts, st.last_frame
                if edge is not None:
                    st.state, st.exit_edge = "left_frame", edge
                    self._recent_exits.setdefault(camera_id, deque(maxlen=50)).append(
                        (ts, uid, st.class_name, edge)
                    )
                    events.append(self._make_event(st, EVT_LEFT_FRAME, frame_id, ts, st.last_conf, st.last_bbox, {
                        "previous_position": st.last_center,
                        "current_position": None,
                        "duration": round(st.last_ts - st.first_ts, 3),
                        "exit_edge": edge,
                        "basis": basis,
                        "frames_absent": gap,
                    }))
                else:
                    st.state = "temporarily_lost"
                    meta_loss = {
                        "previous_position": st.last_center,
                        "current_position": None,
                        "frames_absent": gap,
                        "not_exit_reason": basis,
                        "cause_certainty": "hint_only",
                    }
                    meta_loss.update(self._loss_cause_hint(st, visible_boxes))
                    events.append(self._make_event(st, EVT_TEMP_LOST, frame_id, ts, st.last_conf, st.last_bbox, meta_loss))

            if st.state == "temporarily_lost" and tid_lost_by_tracker:
                st.state = "disappeared"
                events.append(self._make_event(st, EVT_DISAPPEARED, frame_id, ts, st.last_conf, st.last_bbox, {
                    "previous_position": st.last_center,
                    "current_position": None,
                    "duration": round(ts - (st.lost_ts or ts), 3),
                    "reason": "unconfirmed",
                }))
            elif st.state == "left_frame" and tid_lost_by_tracker:
                st.state = "left_frame_closed"

        return events

    def _match_recent_exit(self, camera_id: str, class_name: str, ts: float):
        dq = self._recent_exits.get(camera_id)
        if not dq:
            return None
        for item in reversed(dq):
            if item[2] == class_name and (ts - item[0]) <= self.rules.reentry_link_window_sec:
                return item
        return None

    def _drop_recent_exit(self, camera_id: str, uid: str) -> None:
        dq = self._recent_exits.get(camera_id)
        if dq:
            self._recent_exits[camera_id] = deque((i for i in dq if i[1] != uid), maxlen=50)

    def memory_record(self, uid: str) -> ObjectMemoryRecord:
        st = self._states[uid]
        status_map = {
            "visible": "active",
            "lost_pending": "active",
            "temporarily_lost": "missing",
            "left_frame": "left_frame",
            "left_frame_closed": "left_frame",
            "disappeared": "lost",
        }
        return ObjectMemoryRecord(
            object_uid=st.object_uid,
            camera_id=st.camera_id,
            session_id=st.session_id,
            track_id=st.track_id,
            class_id=st.class_id,
            class_name=st.class_name,
            status=status_map.get(st.state, st.state),
            first_seen_ts=st.first_ts,
            last_seen_ts=st.last_ts,
            first_frame_id=st.first_frame,
            last_frame_id=st.last_frame,
            total_observations=st.obs_count,
            recovery_count=st.recovery_count,
            peak_confidence=st.peak_conf,
            last_bbox_norm=list(st.last_bbox),
            last_center_norm=list(st.last_center),
        )


class EventPipeline:
    """Reused from notebook Cell 7D, adapted to preserve video timestamps."""

    def __init__(
        self,
        memory_service: ObjectMemoryService,
        rules: Optional[EventRules] = None,
        async_writer: bool = True,
    ) -> None:
        self.mem = memory_service
        self.cfg = memory_service.config
        self.detector = EventDetector(rules or EventRules.from_config(self.cfg))
        self._detector_lock = threading.Lock()
        self._q: "queue.Queue" = queue.Queue(maxsize=int(self.cfg.memory_queue_maxsize))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.written_events = 0
        self.written_observations = 0
        if async_writer:
            self._thread = threading.Thread(target=self._run, name="basira-event-writer", daemon=True)
            self._thread.start()

    def submit(self, meta: Dict[str, Any], timestamp_sec: Optional[float] = None) -> List[Dict[str, Any]]:
        if not self.mem.enabled:
            return []
        ts = float(meta.get("timestamp_sec", 0.0) if timestamp_sec is None else timestamp_sec)
        with self._detector_lock:
            events = self.detector.process(meta, now=ts)
            records = {e["object_uid"]: self.detector.memory_record(e["object_uid"]) for e in events}
            obs_items = self._sample_observations(meta, ts)
            for uid, _ in obs_items:
                records.setdefault(uid, self.detector.memory_record(uid))
        batch = {"records": list(records.values()), "events": events, "observations": [o for _, o in obs_items]}
        if events:
            try:
                self._q.put(("lifecycle", batch), timeout=0.5)
            except queue.Full:
                self.mem.dropped_packets["lifecycle"] += 1
        elif batch["observations"]:
            try:
                self._q.put_nowait(("routine", batch))
            except queue.Full:
                self.mem.dropped_packets["routine"] += 1
        return events

    def _sample_observations(self, meta: Dict[str, Any], ts: float):
        out = []
        min_dt = 1.0 / max(0.1, float(self.cfg.observation_sample_hz))
        for det in meta.get("detections", []):
            if det.get("tracking_status") != "tracked":
                continue
            st = self.detector._states.get(det["object_uid"])
            if st is None:
                continue
            if st.last_observation_ts >= 0.0 and (ts - st.last_observation_ts) < min_dt:
                continue
            st.last_observation_ts = ts
            out.append((
                st.object_uid,
                ObservationRecord(
                    object_uid=st.object_uid,
                    camera_id=st.camera_id,
                    frame_id=int(meta["frame_id"]),
                    timestamp_utc=ts,
                    confidence=float(det["confidence"]),
                    bbox_norm=list(det["bbox_norm"]),
                    center_norm=list(det["center_norm"]),
                    lifecycle_state=str(det.get("lifecycle_state", "active")),
                    detection_source=str(meta.get("detection_source", "yolo")),
                ),
            ))
        return out

    def _write_batch(self, batch: Dict[str, Any]) -> None:
        store = self.mem.store
        with store.transaction() as conn:
            for rec in batch["records"]:
                store.upsert_object(rec, conn=conn)
            for o in batch["observations"]:
                store.insert_observation(o, conn=conn)
            for e in batch["events"]:
                store.insert_event(
                    LifecycleEvent(
                        event_id=e["event_id"],
                        event_type=e["event_type"],
                        object_uid=e["object_uid"],
                        camera_id=e["camera_id"],
                        class_name=e["class_name"],
                        track_id=e["track_id"],
                        frame_id=e["frame_id"],
                        timestamp_utc=e["timestamp_utc"],
                        confidence=e["confidence"],
                        bbox_norm=e["bbox_norm"],
                        frame_ref_id=None,
                        metadata=e["metadata"],
                    ),
                    conn=conn,
                )
        self.written_events += len(batch["events"])
        self.written_observations += len(batch["observations"])

    def _run(self) -> None:
        interval = float(self.cfg.memory_flush_interval_sec)
        while not (self._stop.is_set() and self._q.empty()):
            try:
                _, batch = self._q.get(timeout=interval)
            except queue.Empty:
                continue
            try:
                self._write_batch(batch)
            except Exception:
                self.mem.worker_errors += 1
            finally:
                self._q.task_done()

    def flush(self, timeout: float = 5.0) -> bool:
        if self._thread is None:
            return True
        deadline = time.time() + timeout
        while self._q.unfinished_tasks and time.time() < deadline:
            time.sleep(0.01)
        return self._q.unfinished_tasks == 0

    def close(self) -> None:
        self.flush()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
