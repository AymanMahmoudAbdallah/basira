"""Module D: Multi-Object Tracking Service (Reused from `basira_phase3_step2.ipynb`).

Reuses:
- `basira_botsort.yaml` / `basira_bytetrack.yaml` & `load_tracker_config` (Cell 3)
- `extract_appearance_descriptor`, `cosine_similarity`, `_box_center_diag` (Cell 7)
- `CameraTrackingSession` (Cell 7) with 6-signal identity reconciliation and
  track lifecycle management (`new`, `active`, `recovered`, `tentative`, `missing`, `lost`)
- `make_object_uid` scoped per video `job_id`

Note: `HybridOpticalFlowScheduler` from the live-webcam notebook is intentionally
omitted in the offline-video MVP. When `ultralytics` is not installed (e.g., sandbox
unit tests), a lightweight `FallbackIoUTracker` is used and explicitly reported as
`tracker_backend='fallback_iou'` (never claiming BoT-SORT validation).
"""

from __future__ import annotations

import inspect
import math
import time
import uuid
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from app.core.config import BasiraConfig
from app.core.logging import get_logger
from app.services.detection_service import FrameDetections, compute_iou

logger = get_logger("basira.tracking")


def make_object_uid(job_id: str, session_id: str, track_id: int) -> str:
    """Builds a globally unique object identity scoped to a video job."""
    return f"{job_id}:{session_id}:{int(track_id)}"


def extract_appearance_descriptor(
    frame_bgr: np.ndarray, bbox: Sequence[float]
) -> Optional[np.ndarray]:
    """Reused from `basira_phase3_step2.ipynb` Cell 7: 134-dim HSV+Lab descriptor."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox[0]))))
    y1 = max(0, min(h - 1, int(round(bbox[1]))))
    x2 = max(x1 + 1, min(w, int(round(bbox[2]))))
    y2 = max(y1 + 1, min(h, int(round(bbox[3]))))

    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * 0.10), int(bh * 0.10)
    cx1, cy1 = x1 + mx, y1 + my
    cx2, cy2 = max(cx1 + 2, x2 - mx), max(cy1 + 2, y2 - my)

    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    crop_small = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(crop_small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten().astype(np.float32)
    hist_norm = float(np.linalg.norm(hist))
    if hist_norm > 1e-6:
        hist /= hist_norm

    lab = cv2.cvtColor(crop_small, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    lab_stats = np.concatenate([lab.mean(axis=(0, 1)), lab.std(axis=(0, 1))]).astype(np.float32)
    lab_norm = float(np.linalg.norm(lab_stats))
    if lab_norm > 1e-6:
        lab_stats /= lab_norm

    desc = np.concatenate([0.75 * hist, 0.25 * lab_stats]).astype(np.float32)
    total_norm = float(np.linalg.norm(desc))
    return (desc / total_norm) if total_norm > 1e-6 else None


def cosine_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    val = float(np.dot(a, b))
    return max(0.0, min(1.0, val))


def _box_center_diag(bbox: Sequence[float]) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5, math.hypot(w, h), w * h


STITCH_MAX_GAP_SEC = 3.0          # only bridge short occlusions
STITCH_MAX_CENTER_NORM = 0.30     # normalized distance between end of one track and start of the next
STITCH_MIN_SIZE_RATIO = 0.60      # boxes must be within 0.6x..1.67x in diagonal


class FallbackIoUTracker:
    """Temporary Hungarian IoU tracker used ONLY when `ultralytics` is not installed.

    Returns the exact `[x1, y1, x2, y2, track_id, score, cls_id, det_idx]` row format
    expected by `CameraTrackingSession`. Never used when Ultralytics BoT-SORT is available.
    """

    def __init__(self, iou_thresh: float = 0.20, max_age: int = 15) -> None:
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self._next_id = 1
        self._tracks: Dict[int, Dict[str, Any]] = {}
        self._frame_idx = 0

    def update(self, candidates: List[Dict[str, Any]], _frame_bgr: np.ndarray) -> np.ndarray:
        self._frame_idx += 1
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
            cost = np.ones((len(candidates), len(active_tids)), dtype=np.float32)
            for c_i, cand in enumerate(candidates):
                for t_i, tid in enumerate(active_tids):
                    iou = compute_iou(cand["bbox"], self._tracks[tid]["bbox"])
                    cost[c_i, t_i] = 1.0 - iou
            r_ind, c_ind = linear_sum_assignment(cost)
            for c_i, t_i in zip(r_ind, c_ind):
                if (1.0 - float(cost[c_i, t_i])) >= self.iou_thresh:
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
            self._tracks[tid] = {"bbox": list(cand["bbox"]), "last_frame": self._frame_idx}
            x1, y1, x2, y2 = cand["bbox"]
            rows.append([x1, y1, x2, y2, float(tid), float(cand["confidence"]), float(cand["class_id"]), float(c_i)])

        expired = [
            tid for tid, t in self._tracks.items()
            if tid not in matched_tids and (self._frame_idx - t["last_frame"]) > self.max_age
        ]
        for tid in expired:
            self._tracks.pop(tid, None)

        return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 8), dtype=np.float32)


def _create_tracker(config: BasiraConfig) -> Tuple[Any, str]:
    """Instantiates Ultralytics BoT-SORT/ByteTrack, or `FallbackIoUTracker` if unavailable."""
    try:
        from ultralytics.trackers.bot_sort import BOTSORT  # type: ignore
        from ultralytics.trackers.byte_tracker import BYTETracker  # type: ignore
        from ultralytics.utils import IterableSimpleNamespace  # type: ignore

        t_type = config.tracker_type.strip().lower()
        cfg_path = config.tracker_config_path
        if cfg_path.exists():
            cfg_dict = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        elif not config.allow_mock_fallback:
            raise FileNotFoundError(
                f"Tracker config file not found at '{cfg_path}' and allow_mock_fallback=False."
            )
        else:
            cfg_dict = {}

        cfg_dict["tracker_type"] = t_type
        cfg_dict["track_high_thresh"] = float(config.track_high_thresh)
        cfg_dict["track_low_thresh"] = float(config.track_low_thresh)
        cfg_dict["new_track_thresh"] = float(config.new_track_thresh)
        cfg_dict["track_buffer"] = int(config.track_buffer)
        cfg_dict["match_thresh"] = float(config.match_thresh)
        if t_type == "botsort":
            cfg_dict["gmc_method"] = (
                "sparseOptFlow" if config.enable_camera_motion_compensation else "none"
            )
            cfg_dict["with_reid"] = False

        args = IterableSimpleNamespace(**cfg_dict)
        tracker_cls = {"bytetrack": BYTETracker, "botsort": BOTSORT}.get(t_type, BOTSORT)
        init_params = inspect.signature(tracker_cls.__init__).parameters
        if "frame_rate" in init_params:
            tracker = tracker_cls(args=args, frame_rate=max(1, int(round(config.sampling_fps))))
        else:
            tracker = tracker_cls(args=args)

        if hasattr(tracker, "reset_id"):
            try:
                tracker.reset_id()
            except Exception:
                pass
        return tracker, t_type
    except ImportError as exc:
        if not config.allow_mock_fallback:
            raise RuntimeError(
                "Ultralytics BoT-SORT/ByteTrack unavailable and allow_mock_fallback=False. "
                "Install ultralytics>=8.3.0 instead of falling back to FallbackIoUTracker."
            ) from exc
        logger.warning(
            "Ultralytics not installed; using FallbackIoUTracker for testing. "
            "BoT-SORT tracking is NOT validated in this environment."
        )
        return FallbackIoUTracker(max_age=config.track_buffer), "fallback_iou"


class CameraTrackingSession:
    """Reused & adapted from `basira_phase3_step2.ipynb` Cell 7.

    Maintains job-scoped tracking state (`job_id` + `session_id`), 6-signal identity
    reconciliation, and video-timestamped trajectories for multiple instances of the
    target class.
    """

    def __init__(
        self,
        job_id: str,
        target_class_id: int,
        target_class_name: str,
        config: BasiraConfig,
    ) -> None:
        self.job_id = job_id
        self.camera_id = job_id  # Preserves MemoryStore / EventDetector contract
        self.session_id: str = uuid.uuid4().hex[:12]
        self.target_class_id = target_class_id
        self.target_class_name = target_class_name
        self.config = config
        self.tracker, self.tracker_backend = _create_tracker(config)

        self.next_id_counter: int = 0
        self.next_canonical_id: int = 1
        self.raw_to_canonical_id: Dict[int, int] = {}
        self.frame_id: int = 0
        self.last_video_ts: float = 0.0

        self.seen_track_ids: Set[int] = set()
        self.trails: Dict[int, deque] = {}
        self.trails_norm: Dict[int, deque] = {}
        self.track_records: Dict[int, Dict[str, Any]] = {}

        self.new_tracks_total: int = 0
        self.recovered_tracks_total: int = 0
        self.lost_tracks_total: int = 0
        self.estimated_id_switches: int = 0

    def _allocate_canonical_id(self) -> int:
        cid = self.next_canonical_id
        self.next_canonical_id += 1
        return cid

    def _compute_reconcile_score(
        self,
        cand_bbox: List[float],
        cand_desc: Optional[np.ndarray],
        rec: Dict[str, Any],
        dt_sec: float,
    ) -> float:
        if rec["class_id"] != self.target_class_id:
            return 0.0

        cx, cy, c_diag, c_area = _box_center_diag(cand_bbox)
        lx, ly, l_diag, l_area = _box_center_diag(rec["last_bbox"])

        vx, vy = rec.get("velocity", (0.0, 0.0))
        dt_frames = max(1.0, min(6.0, dt_sec * max(1.0, self.config.sampling_fps)))
        pred_cx = lx + vx * dt_frames * 0.5
        pred_cy = ly + vy * dt_frames * 0.5
        pw = rec["last_bbox"][2] - rec["last_bbox"][0]
        ph = rec["last_bbox"][3] - rec["last_bbox"][1]
        pred_bbox = [pred_cx - pw * 0.5, pred_cy - ph * 0.5, pred_cx + pw * 0.5, pred_cy + ph * 0.5]

        ref_diag = max(12.0, 0.5 * (c_diag + l_diag))
        center_dist_norm = math.hypot(cx - pred_cx, cy - pred_cy) / ref_diag
        dt_scale = max(1.0, min(2.2, dt_sec / 0.5))
        if center_dist_norm > (self.config.max_recovery_center_dist * dt_scale):
            return 0.0

        s_iou = max(compute_iou(cand_bbox, rec["last_bbox"]), compute_iou(cand_bbox, pred_bbox))
        s_center = math.exp(-1.4 * center_dist_norm)
        s_size = min(c_area, l_area) / max(c_area, l_area) if max(c_area, l_area) > 0 else 0.0
        missed = max(0, self.frame_id - rec["last_frame"])
        s_time = math.exp(-0.04 * missed)

        if self.config.enable_appearance_matching:
            s_app = cosine_similarity(cand_desc, rec.get("appearance"))
            if rec.get("appearance") is not None and cand_desc is not None and s_app < self.config.min_appearance_sim:
                return 0.0
            return 0.20 * s_iou + 0.30 * s_center + 0.15 * s_size + 0.30 * s_app + 0.05 * s_time
        return 0.28 * s_iou + 0.42 * s_center + 0.22 * s_size + 0.08 * s_time

    def update(
        self,
        frame_bgr: np.ndarray,
        frame_detections: FrameDetections,
    ) -> Dict[str, Any]:
        """Updates tracker state for one sampled frame with preserved video timestamp."""
        t_trk_start = time.perf_counter()
        video_ts = float(frame_detections.timestamp_sec)
        dt_sec = max(0.01, video_ts - self.last_video_ts) if self.frame_id > 0 else (1.0 / max(1.0, self.config.sampling_fps))
        self.last_video_ts = video_ts
        self.frame_id += 1

        frame_h, frame_w = frame_bgr.shape[:2]
        passed_candidates = frame_detections.candidates

        if self.tracker_backend == "fallback_iou":
            tracks_arr = self.tracker.update(passed_candidates, frame_bgr)
        else:
            from ultralytics.engine.results import Boxes  # type: ignore
            from ultralytics.trackers.basetrack import BaseTrack  # type: ignore

            boxes_input = frame_detections.raw_boxes_obj
            if boxes_input is None:
                boxes_input = Boxes(np.zeros((0, 6), dtype=np.float32), (frame_h, frame_w))
            elif isinstance(boxes_input, np.ndarray):
                # Newer ultralytics trackers read results.conf / results.xywh, so a bare
                # (N,6) array is not enough; wrap it in the same Boxes container the empty
                # case already uses. Older versions accept either, so this works on both.
                import torch as _torch  # local import: only needed on this path
                _arr = boxes_input if boxes_input.size else np.zeros((0, 6), dtype=np.float32)
                boxes_input = Boxes(
                    _torch.as_tensor(np.asarray(_arr, dtype=np.float32)), (frame_h, frame_w)
                )

            uses_global_counter = hasattr(BaseTrack, "_count")
            if uses_global_counter:
                BaseTrack._count = self.next_id_counter
            tracks_arr = self.tracker.update(boxes_input, frame_bgr)
            if uses_global_counter:
                self.next_id_counter = int(BaseTrack._count)

        raw_items: List[Dict[str, Any]] = []
        matched_cand_indices: Set[int] = set()
        if tracks_arr is not None and len(tracks_arr) > 0:
            tracks_2d = np.atleast_2d(tracks_arr)
            for row in tracks_2d:
                x1 = max(0.0, min(float(frame_w), float(row[0])))
                y1 = max(0.0, min(float(frame_h), float(row[1])))
                x2 = max(0.0, min(float(frame_w), float(row[2])))
                y2 = max(0.0, min(float(frame_h), float(row[3])))
                raw_tid = int(row[4])
                score = float(row[5])
                cls_id = int(row[6])
                det_idx = int(row[7]) if tracks_2d.shape[1] >= 8 else -1
                if cls_id != self.target_class_id:
                    continue
                if 0 <= det_idx < len(passed_candidates):
                    matched_cand_indices.add(det_idx)
                desc = (
                    extract_appearance_descriptor(frame_bgr, [x1, y1, x2, y2])
                    if self.config.enable_appearance_matching
                    else None
                )
                raw_items.append({
                    "raw_tid": raw_tid,
                    "bbox_f": [x1, y1, x2, y2],
                    "score": score,
                    "cls_id": cls_id,
                    "desc": desc,
                })

        already_mapped_active: Set[int] = set()
        pending_new_items: List[int] = []
        item_canonical_ids: Dict[int, int] = {}

        for i, item in enumerate(raw_items):
            rtid = item["raw_tid"]
            if rtid in self.raw_to_canonical_id:
                cid = self.raw_to_canonical_id[rtid]
                rec = self.track_records.get(cid)
                if rec is not None and rec["status"] != "lost" and cid not in already_mapped_active:
                    item_canonical_ids[i] = cid
                    already_mapped_active.add(cid)
                    continue
            pending_new_items.append(i)

        eligible_missing = [
            cid
            for cid, r in self.track_records.items()
            if r["status"] == "missing"
            and cid not in already_mapped_active
            and (self.frame_id - r["last_frame"]) <= self.config.track_buffer
        ]

        if pending_new_items and eligible_missing:
            score_mat = np.zeros((len(pending_new_items), len(eligible_missing)), dtype=np.float32)
            for r_i, item_idx in enumerate(pending_new_items):
                for c_i, cid in enumerate(eligible_missing):
                    score_mat[r_i, c_i] = self._compute_reconcile_score(
                        raw_items[item_idx]["bbox_f"],
                        raw_items[item_idx]["desc"],
                        self.track_records[cid],
                        dt_sec,
                    )
            row_ind, col_ind = linear_sum_assignment(-score_mat)
            for r_i, c_i in zip(row_ind, col_ind):
                if float(score_mat[r_i, c_i]) >= self.config.recovery_min_score:
                    item_idx = pending_new_items[r_i]
                    cid = eligible_missing[c_i]
                    rtid = raw_items[item_idx]["raw_tid"]
                    self.raw_to_canonical_id[rtid] = cid
                    item_canonical_ids[item_idx] = cid
                    already_mapped_active.add(cid)

        for item_idx in pending_new_items:
            if item_idx not in item_canonical_ids:
                rtid = raw_items[item_idx]["raw_tid"]
                new_cid = self._allocate_canonical_id()
                self.raw_to_canonical_id[rtid] = new_cid
                item_canonical_ids[item_idx] = new_cid
                already_mapped_active.add(new_cid)

        detections: List[Dict[str, Any]] = []
        new_ids: List[int] = []
        active_ids: List[int] = []
        recovered_ids: List[int] = []
        tentative_ids: List[int] = []

        for i, item in enumerate(raw_items):
            tid = item_canonical_ids[i]
            x1, y1, x2, y2 = item["bbox_f"]
            score = item["score"]
            desc = item["desc"]

            bx1, by1, bx2, by2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
            cx = int(round((x1 + x2) * 0.5))
            cy = int(round((y1 + y2) * 0.5))
            cx_norm = round(max(0.0, min(1.0, cx / float(frame_w))), 4)
            cy_norm = round(max(0.0, min(1.0, cy / float(frame_h))), 4)
            bbox_norm = [
                round(max(0.0, min(1.0, x1 / float(frame_w))), 4),
                round(max(0.0, min(1.0, y1 / float(frame_h))), 4),
                round(max(0.0, min(1.0, x2 / float(frame_w))), 4),
                round(max(0.0, min(1.0, y2 / float(frame_h))), 4),
            ]

            if tid not in self.track_records:
                confirmed_now = (self.config.confirm_hits_required <= 1) or (
                    score >= self.config.strong_conf_bypass
                )
                lifecycle_state = "new" if confirmed_now else "tentative"
                if confirmed_now:
                    self.seen_track_ids.add(tid)
                    self.new_tracks_total += 1
                    new_ids.append(tid)
                else:
                    tentative_ids.append(tid)

                self.track_records[tid] = {
                    "class_id": self.target_class_id,
                    "class_name": self.target_class_name,
                    "first_frame": self.frame_id,
                    "last_frame": self.frame_id,
                    "first_seen_sec": video_ts,
                    "last_seen_sec": video_ts,
                    "hits": 1,
                    "missed_frames": 0,
                    "confirmed": confirmed_now,
                    "status": lifecycle_state,
                    "last_bbox": [x1, y1, x2, y2],
                    "last_conf": score,
                    "peak_conf": score,
                    "recovery_count": 0,
                    "velocity": (0.0, 0.0),
                    "appearance": desc,
                    "bbox_history": [[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]],
                    "bbox_norm_history": [bbox_norm],
                    "timestamps_sec": [video_ts],
                    "confidences": [round(score, 4)],
                }
            else:
                rec = self.track_records[tid]
                prev_cx, prev_cy, _, _ = _box_center_diag(rec["last_bbox"])
                step_gap = max(1, self.frame_id - rec["last_frame"])
                vx_new = (cx - prev_cx) / step_gap
                vy_new = (cy - prev_cy) / step_gap
                old_vx, old_vy = rec.get("velocity", (0.0, 0.0))
                rec["velocity"] = (0.45 * old_vx + 0.55 * vx_new, 0.45 * old_vy + 0.55 * vy_new)
                rec["hits"] += 1
                rec["missed_frames"] = 0
                rec["last_frame"] = self.frame_id
                rec["last_seen_sec"] = video_ts
                rec["last_bbox"] = [x1, y1, x2, y2]
                rec["last_conf"] = score
                rec["peak_conf"] = max(rec["peak_conf"], score)
                rec["bbox_history"].append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])
                rec["bbox_norm_history"].append(bbox_norm)
                rec["timestamps_sec"].append(video_ts)
                rec["confidences"].append(round(score, 4))

                if desc is not None:
                    if rec["appearance"] is None:
                        rec["appearance"] = desc
                    else:
                        alpha = self.config.appearance_ema_alpha
                        blended = (1.0 - alpha) * rec["appearance"] + alpha * desc
                        nrm = float(np.linalg.norm(blended))
                        rec["appearance"] = (blended / nrm) if nrm > 1e-6 else rec["appearance"]

                if not rec["confirmed"]:
                    if rec["hits"] >= self.config.confirm_hits_required or score >= self.config.strong_conf_bypass:
                        rec["confirmed"] = True
                        lifecycle_state = "new"
                        self.seen_track_ids.add(tid)
                        self.new_tracks_total += 1
                        new_ids.append(tid)
                    else:
                        lifecycle_state = "tentative"
                        tentative_ids.append(tid)
                elif rec["status"] == "missing":
                    lifecycle_state = "recovered"
                    rec["recovery_count"] += 1
                    self.recovered_tracks_total += 1
                    recovered_ids.append(tid)
                else:
                    lifecycle_state = "active"
                rec["status"] = lifecycle_state

            if self.track_records[tid]["confirmed"]:
                active_ids.append(tid)

            if tid not in self.trails:
                self.trails[tid] = deque(maxlen=self.config.trail_max_length)
                self.trails_norm[tid] = deque(maxlen=self.config.trail_max_length)
            self.trails[tid].append([cx, cy])
            self.trails_norm[tid].append([cx_norm, cy_norm])

            age_frames = self.frame_id - self.track_records[tid]["first_frame"] + 1
            detections.append({
                "class_id": self.target_class_id,
                "class_name": self.target_class_name,
                "track_id": tid,
                "object_uid": make_object_uid(self.job_id, self.session_id, tid),
                "confidence": round(score, 4),
                "bbox": [bx1, by1, bx2, by2],
                "bbox_norm": bbox_norm,
                "center": [cx, cy],
                "center_norm": [cx_norm, cy_norm],
                "tracking_status": "tracked" if self.track_records[tid]["confirmed"] else "tentative",
                "lifecycle_state": lifecycle_state,
                "track_age_frames": age_frames,
                "timestamp_sec": video_ts,
                "trail": list(self.trails[tid]),
                "trail_norm": list(self.trails_norm[tid]),
            })

        seen_now = set(active_ids) | set(tentative_ids)
        missing_ids: List[int] = []
        lost_ids: List[int] = []
        to_purge: List[int] = []

        for tid, rec in self.track_records.items():
            if tid in seen_now:
                continue
            if rec["status"] == "lost":
                lost_ids.append(tid)
                continue
            if not rec["confirmed"]:
                to_purge.append(tid)
                continue
            rec["missed_frames"] = self.frame_id - rec["last_frame"]
            if rec["missed_frames"] <= self.config.track_buffer:
                rec["status"] = "missing"
                missing_ids.append(tid)
            else:
                rec["status"] = "lost"
                self.lost_tracks_total += 1
                lost_ids.append(tid)

        for tid in to_purge:
            self.track_records.pop(tid, None)
            self.trails.pop(tid, None)
            self.trails_norm.pop(tid, None)

        return {
            "job_id": self.job_id,
            "camera_id": self.camera_id,
            "session_id": self.session_id,
            "frame_id": self.frame_id,
            "timestamp_sec": video_ts,
            "target": self.target_class_name,
            "target_class_id": self.target_class_id,
            "tracker_backend": self.tracker_backend,
            "detections": detections,
            "detection_count": len(detections),
            "active_track_count": len(active_ids),
            "missing_track_count": len(missing_ids),
            "lost_track_count": len(lost_ids),
            "unique_track_ids_count": len(self.seen_track_ids),
            "track_lifecycle": {
                "tentative_ids": sorted(tentative_ids),
                "new_ids": sorted(new_ids),
                "active_ids": sorted(active_ids),
                "recovered_ids": sorted(recovered_ids),
                "missing_ids": sorted(missing_ids),
                "lost_ids": sorted(lost_ids),
            },
            "detection_source": "yolo",
            "tracking_time_ms": round((time.perf_counter() - t_trk_start) * 1000.0, 3),
        }

    def _stitch_occlusion_gaps(self, trajectories: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Join a track that reappears as a new id after a short occlusion.

        Conservative on purpose: same class, a gap of at most STITCH_MAX_GAP_SEC, a similar
        box size, and a start position within STITCH_MAX_CENTER_NORM of where the earlier
        track ended. Every stitch is logged with both track ids, the gap and the evidence so
        a wrong join can be seen in the run log instead of hiding in the output.
        """
        if len(trajectories) < 2:
            return trajectories
        ordered = sorted(trajectories, key=lambda t: t["first_seen_sec"])
        merged: List[Dict[str, Any]] = []
        for traj in ordered:
            joined = False
            for host in merged:
                if host["class_id"] != traj["class_id"]:
                    continue
                gap = float(traj["first_seen_sec"]) - float(host["last_seen_sec"])
                if gap <= 0 or gap > STITCH_MAX_GAP_SEC:
                    continue
                host_last = host["bbox_norm_history"][-1] if host["bbox_norm_history"] else None
                new_first = traj["bbox_norm_history"][0] if traj["bbox_norm_history"] else None
                if host_last is None or new_first is None:
                    continue
                hc = ((host_last[0] + host_last[2]) * 0.5, (host_last[1] + host_last[3]) * 0.5)
                nc = ((new_first[0] + new_first[2]) * 0.5, (new_first[1] + new_first[3]) * 0.5)
                center_dist = math.hypot(hc[0] - nc[0], hc[1] - nc[1])
                h_diag = math.hypot(host_last[2] - host_last[0], host_last[3] - host_last[1])
                n_diag = math.hypot(new_first[2] - new_first[0], new_first[3] - new_first[1])
                size_ratio = (n_diag / h_diag) if h_diag > 0 else 0.0
                if center_dist > STITCH_MAX_CENTER_NORM:
                    continue
                if not (STITCH_MIN_SIZE_RATIO <= size_ratio <= (1.0 / STITCH_MIN_SIZE_RATIO)):
                    continue
                logger.warning(
                    "track re-identification: joined track %s into track %s | class=%s gap=%.2fs "
                    "center_dist=%.3f size_ratio=%.2f",
                    traj["track_id"], host["track_id"], traj["class_name"], gap, center_dist, size_ratio,
                )
                host["bbox_history"].extend(traj["bbox_history"])
                host["bbox_norm_history"].extend(traj["bbox_norm_history"])
                host["timestamps_sec"].extend(traj["timestamps_sec"])
                host.setdefault("confidences", []).extend(traj.get("confidences", []))
                host["last_seen_sec"] = traj["last_seen_sec"]
                host["observation_count"] = int(host["observation_count"]) + int(traj["observation_count"])
                host["peak_confidence"] = max(host["peak_confidence"], traj["peak_confidence"])
                host["recovery_count"] = int(host.get("recovery_count", 0)) + int(traj.get("recovery_count", 0)) + 1
                host["stitched_track_ids"] = host.get("stitched_track_ids", []) + [traj["track_id"]]
                joined = True
                break
            if not joined:
                merged.append(traj)
        return merged

    def export_trajectories(self) -> List[Dict[str, Any]]:
        """Exports complete per-object trajectories for the finished video job."""
        trajectories: List[Dict[str, Any]] = []
        for tid in sorted(self.track_records.keys()):
            rec = self.track_records[tid]
            if not rec["confirmed"]:
                continue
            trajectories.append({
                "track_id": tid,
                "object_uid": make_object_uid(self.job_id, self.session_id, tid),
                "class_id": rec["class_id"],
                "class_name": rec["class_name"],
                "first_seen_sec": rec["first_seen_sec"],
                "last_seen_sec": rec["last_seen_sec"],
                "observation_count": rec["hits"],
                "peak_confidence": round(float(rec["peak_conf"]), 4),
                "recovery_count": rec["recovery_count"],
                "final_status": rec["status"],
                "bbox_history": rec["bbox_history"],
                "bbox_norm_history": rec["bbox_norm_history"],
                "timestamps_sec": rec["timestamps_sec"],
                "confidences": rec["confidences"],
            })
        return self._stitch_occlusion_gaps(trajectories)
