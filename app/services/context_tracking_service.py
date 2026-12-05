"""Phase 2: Independent Multi-Class Context Tracking Service.

Tracks contextual objects (`frame_detections.context_candidates`) independently of the
target tracker (`CameraTrackingSession`), using a separate namespace (`job_id:ctx:session_id:tid`)
and strict class-aware association so different classes are never merged and target tracking
state is never altered.
"""

from __future__ import annotations

import math
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.core.config import BasiraConfig
from app.core.logging import get_logger
from app.services.detection_service import FrameDetections, compute_iou
from app.services.tracking_service import _create_tracker, extract_appearance_descriptor

logger = get_logger("basira.context_tracking")


def make_context_uid(job_id: str, session_id: str, track_id: int) -> str:
    """Builds a context-namespaced unique object identity scoped to a video job."""
    return f"{job_id}:ctx:{session_id}:{int(track_id)}"


class FallbackContextIoUTracker:
    """Class-aware Hungarian IoU + center-proximity tracker used ONLY when `allow_mock_fallback=True`
    and Ultralytics is not installed. Never merges different classes into one track.
    """

    def __init__(self, iou_thresh: float = 0.20, max_age: int = 15, max_center_dist_norm: float = 0.25) -> None:
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.max_center_dist_norm = max_center_dist_norm
        self._next_id = 1
        self._tracks: Dict[int, Dict[str, Any]] = {}
        self._frame_idx = 0

    def update(self, candidates: List[Dict[str, Any]], frame_bgr: np.ndarray) -> np.ndarray:
        self._frame_idx += 1
        h, w = frame_bgr.shape[:2]
        diag = max(1.0, math.hypot(float(w), float(h)))

        if not candidates:
            expired = [
                tid for tid, t in self._tracks.items()
                if (self._frame_idx - t["last_frame"]) > self.max_age
            ]
            for tid in expired:
                self._tracks.pop(tid, None)
            return np.zeros((0, 8), dtype=np.float32)

        active_tids = list(self._tracks.keys())
        matched_tids: Set[int] = set()
        matched_cands: Set[int] = set()
        rows: List[List[float]] = []

        if active_tids:
            cost = np.full((len(candidates), len(active_tids)), 1e6, dtype=np.float32)
            for c_i, cand in enumerate(candidates):
                cx1, cy1, cx2, cy2 = cand["bbox"]
                ccx, ccy = (cx1 + cx2) * 0.5, (cy1 + cy2) * 0.5
                for t_i, tid in enumerate(active_tids):
                    trk = self._tracks[tid]
                    # Strict class-aware association: never merge different classes
                    if int(cand["class_id"]) != int(trk["class_id"]):
                        continue
                    iou = compute_iou(cand["bbox"], trk["bbox"])
                    tx1, ty1, tx2, ty2 = trk["bbox"]
                    tcx, tcy = (tx1 + tx2) * 0.5, (ty1 + ty2) * 0.5
                    dist_norm = math.hypot(ccx - tcx, ccy - tcy) / diag
                    if iou >= self.iou_thresh:
                        cost[c_i, t_i] = 1.0 - iou
                    elif dist_norm <= self.max_center_dist_norm:
                        cost[c_i, t_i] = 1.0 + dist_norm

            r_ind, c_ind = linear_sum_assignment(cost)
            for c_i, t_i in zip(r_ind, c_ind):
                if float(cost[c_i, t_i]) < 1e5:
                    tid = active_tids[t_i]
                    cand = candidates[c_i]
                    self._tracks[tid]["bbox"] = list(cand["bbox"])
                    self._tracks[tid]["last_frame"] = self._frame_idx
                    matched_tids.add(tid)
                    matched_cands.add(c_i)
                    x1, y1, x2, y2 = cand["bbox"]
                    rows.append([x1, y1, x2, y2, float(tid), float(cand["confidence"]), float(cand["class_id"]), float(c_i)])

        for c_i, cand in enumerate(candidates):
            if c_i in matched_cands:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = {
                "bbox": list(cand["bbox"]),
                "class_id": int(cand["class_id"]),
                "last_frame": self._frame_idx,
            }
            x1, y1, x2, y2 = cand["bbox"]
            rows.append([x1, y1, x2, y2, float(tid), float(cand["confidence"]), float(cand["class_id"]), float(c_i)])

        expired = [
            tid for tid, t in self._tracks.items()
            if tid not in matched_tids and (self._frame_idx - t["last_frame"]) > self.max_age
        ]
        for tid in expired:
            self._tracks.pop(tid, None)

        return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 8), dtype=np.float32)


class ContextTrackingSession:
    """Independent tracker for all supported non-target context classes."""

    def __init__(
        self,
        job_id: str,
        class_names: Dict[int, str],
        config: BasiraConfig,
        _boxes_cls: Optional[Any] = None,
    ) -> None:
        self.job_id = job_id
        self.session_id = uuid.uuid4().hex[:12]
        self.class_names = dict(class_names)
        self.config = config

        # Validate tracker availability strictly (refuses fallback if allow_mock_fallback=False)
        _, base_backend = _create_tracker(config)
        self.tracker_backend = (
            "fallback_context_iou" if base_backend == "fallback_iou" else f"context_{base_backend}"
        )
        self._boxes_cls = _boxes_cls
        self._class_trackers: Dict[int, Any] = {}
        self._class_id_counters: Dict[int, int] = {}
        self._fallback_tracker: Optional[FallbackContextIoUTracker] = (
            FallbackContextIoUTracker(max_age=config.track_buffer)
            if base_backend == "fallback_iou"
            else None
        )

        self.frame_id: int = 0
        self.next_canonical_id: int = 1
        self.raw_to_canonical_id: Dict[Tuple[int, int], int] = {}
        self.track_records: Dict[int, Dict[str, Any]] = {}

    def _get_or_create_class_tracker(self, class_id: int) -> Any:
        if class_id not in self._class_trackers:
            tracker, _ = _create_tracker(self.config)
            self._class_trackers[class_id] = tracker
            self._class_id_counters[class_id] = 0
        return self._class_trackers[class_id]

    def _allocate_canonical_id(self) -> int:
        cid = self.next_canonical_id
        self.next_canonical_id += 1
        return cid

    def update(self, frame_bgr: np.ndarray, frame_detections: FrameDetections) -> Dict[str, Any]:
        """Updates context tracks from `frame_detections.context_candidates`."""
        self.frame_id += 1
        video_ts = float(frame_detections.timestamp_sec)
        frame_h, frame_w = frame_bgr.shape[:2]
        ctx_cands = frame_detections.context_candidates or []

        raw_rows: List[Tuple[int, List[float], float, int]] = []
        if self._fallback_tracker is not None:
            arr = self._fallback_tracker.update(ctx_cands, frame_bgr)
            if arr is not None and len(arr) > 0:
                for row in np.atleast_2d(arr):
                    raw_rows.append((
                        int(row[4]),
                        [float(row[0]), float(row[1]), float(row[2]), float(row[3])],
                        float(row[5]),
                        int(row[6]),
                    ))
        else:
            by_class: Dict[int, List[Dict[str, Any]]] = {}
            for cand in ctx_cands:
                by_class.setdefault(int(cand["class_id"]), []).append(cand)

            classes_to_update = sorted(set(self._class_trackers.keys()) | set(by_class.keys()))
            if classes_to_update:
                if self._boxes_cls is not None:
                    Boxes = self._boxes_cls
                    BaseTrack = None
                else:
                    from ultralytics.engine.results import Boxes  # type: ignore
                    from ultralytics.trackers.basetrack import BaseTrack  # type: ignore

                for cls_id in classes_to_update:
                    tracker = self._get_or_create_class_tracker(cls_id)
                    cls_cands = by_class.get(cls_id, [])
                    if cls_cands:
                        box_rows = np.array(
                            [
                                [
                                    float(c["bbox"][0]),
                                    float(c["bbox"][1]),
                                    float(c["bbox"][2]),
                                    float(c["bbox"][3]),
                                    float(c["confidence"]),
                                    float(cls_id),
                                ]
                                for c in cls_cands
                            ],
                            dtype=np.float32,
                        )
                    else:
                        box_rows = np.zeros((0, 6), dtype=np.float32)

                    boxes_input = Boxes(box_rows, (frame_h, frame_w))
                    uses_global = BaseTrack is not None and hasattr(BaseTrack, "_count")
                    if uses_global:
                        BaseTrack._count = self._class_id_counters[cls_id]
                    arr = tracker.update(boxes_input, frame_bgr)
                    if uses_global:
                        self._class_id_counters[cls_id] = int(BaseTrack._count)
                    if arr is not None and len(arr) > 0:
                        for row in np.atleast_2d(arr):
                            raw_rows.append((
                                int(row[4]),
                                [float(row[0]), float(row[1]), float(row[2]), float(row[3])],
                                float(row[5]),
                                cls_id,
                            ))

        active_ids: Set[int] = set()
        tracked_detections: List[Dict[str, Any]] = []

        for raw_tid, bbox_f, score, cls_id in raw_rows:
            x1 = max(0.0, min(float(frame_w), bbox_f[0]))
            y1 = max(0.0, min(float(frame_h), bbox_f[1]))
            x2 = max(x1 + 1.0, min(float(frame_w), bbox_f[2]))
            y2 = max(y1 + 1.0, min(float(frame_h), bbox_f[3]))

            key = (cls_id, raw_tid)
            tid = self.raw_to_canonical_id.get(key)
            if tid is None or (tid in self.track_records and self.track_records[tid]["class_id"] != cls_id):
                tid = self._allocate_canonical_id()
                self.raw_to_canonical_id[key] = tid

            active_ids.add(tid)
            bbox_norm = [
                round(max(0.0, min(1.0, x1 / float(frame_w))), 4),
                round(max(0.0, min(1.0, y1 / float(frame_h))), 4),
                round(max(0.0, min(1.0, x2 / float(frame_w))), 4),
                round(max(0.0, min(1.0, y2 / float(frame_h))), 4),
            ]
            cname = self.class_names.get(cls_id, str(cls_id))
            desc = (
                extract_appearance_descriptor(frame_bgr, [x1, y1, x2, y2])
                if self.config.enable_appearance_matching
                else None
            )

            if tid not in self.track_records:
                self.track_records[tid] = {
                    "class_id": cls_id,
                    "class_name": cname,
                    "first_frame": self.frame_id,
                    "last_frame": self.frame_id,
                    "first_seen_sec": video_ts,
                    "last_seen_sec": video_ts,
                    "hits": 1,
                    "missed_frames": 0,
                    "status": "active",
                    "last_bbox": [x1, y1, x2, y2],
                    "peak_conf": score,
                    "appearance": desc,
                    "bbox_history": [[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]],
                    "bbox_norm_history": [bbox_norm],
                    "timestamps_sec": [video_ts],
                    "confidences": [round(score, 4)],
                }
            else:
                rec = self.track_records[tid]
                rec["hits"] += 1
                rec["missed_frames"] = 0
                rec["last_frame"] = self.frame_id
                rec["last_seen_sec"] = video_ts
                rec["status"] = "active"
                rec["last_bbox"] = [x1, y1, x2, y2]
                rec["peak_conf"] = max(rec["peak_conf"], score)
                rec["bbox_history"].append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])
                rec["bbox_norm_history"].append(bbox_norm)
                rec["timestamps_sec"].append(video_ts)
                rec["confidences"].append(round(score, 4))

            tracked_detections.append({
                "class_id": cls_id,
                "class_name": cname,
                "track_id": tid,
                "object_uid": make_context_uid(self.job_id, self.session_id, tid),
                "confidence": round(score, 4),
                "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                "bbox_norm": bbox_norm,
                "timestamp_sec": video_ts,
                "role": "context",
            })

        # Update missing/lost lifecycle for absent context tracks without fabricating boxes
        for tid, rec in self.track_records.items():
            if tid in active_ids or rec["status"] == "lost":
                continue
            rec["missed_frames"] = self.frame_id - rec["last_frame"]
            rec["status"] = "missing" if rec["missed_frames"] <= self.config.track_buffer else "lost"

        return {
            "job_id": self.job_id,
            "session_id": self.session_id,
            "frame_id": self.frame_id,
            "timestamp_sec": video_ts,
            "tracker_backend": self.tracker_backend,
            "detections": tracked_detections,
            "raw_context_observations": ctx_cands,
        }

    def export_trajectories(self) -> List[Dict[str, Any]]:
        """Exports complete per-object context trajectories (confirmed >=1 observation)."""
        trajectories: List[Dict[str, Any]] = []
        for tid in sorted(self.track_records.keys()):
            rec = self.track_records[tid]
            trajectories.append({
                "track_id": tid,
                "object_uid": make_context_uid(self.job_id, self.session_id, tid),
                "class_id": rec["class_id"],
                "class_name": rec["class_name"],
                "first_seen_sec": rec["first_seen_sec"],
                "last_seen_sec": rec["last_seen_sec"],
                "observation_count": rec["hits"],
                "peak_confidence": round(float(rec["peak_conf"]), 4),
                "recovery_count": 0,
                "final_status": rec["status"],
                "bbox_history": rec["bbox_history"],
                "bbox_norm_history": rec["bbox_norm_history"],
                "timestamps_sec": rec["timestamps_sec"],
                "confidences": rec["confidences"],
            })
        return trajectories
