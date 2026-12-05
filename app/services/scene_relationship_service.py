"""Phase 2: Deterministic Spatial & Temporal Scene Relationship Analysis.

Computes geometric relationships (`LEFT_OF`, `RIGHT_OF`, `ABOVE`, `BELOW`,
`OVERLAPPING`, `CONTAINS`, `INSIDE`, `NEAR`) between Target <-> Context and
Context <-> Context tracked objects, and summarizes their temporal persistence
and state transitions across sampled frames.

Strictly geometric: does NOT infer semantic actions (`HOLDING`, `INTERACTING`,
`PICKUP`, etc.) and does NOT emit Phase 3 lifecycle/interaction events.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.core.config import BasiraConfig
from app.schemas.result import (
    SpatialRelationshipObservation,
    TemporalRelationshipSummary,
)
from app.services.detection_service import compute_iou


def _is_valid_norm_box(box: Sequence[float]) -> bool:
    if len(box) != 4:
        return False
    x1, y1, x2, y2 = [float(v) for v in box]
    if any(math.isnan(v) or math.isinf(v) for v in (x1, y1, x2, y2)):
        return False
    return (x2 > x1) and (y2 > y1) and (x2 > 0.0) and (y2 > 0.0) and (x1 < 1.0) and (y1 < 1.0)


def _box_metrics(box_a: Sequence[float], box_b: Sequence[float]) -> Dict[str, float]:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    acx, acy = (ax1 + ax2) * 0.5, (ay1 + ay2) * 0.5
    bcx, bcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
    center_dist = math.hypot(acx - bcx, acy - bcy)

    gap_x = max(0.0, ax1 - bx2, bx1 - ax2)
    gap_y = max(0.0, ay1 - by2, by1 - ay2)
    edge_dist = math.hypot(gap_x, gap_y)

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-9, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-9, (bx2 - bx1) * (by2 - by1))
    iou = compute_iou(box_a, box_b)

    return {
        "dx": acx - bcx,
        "dy": acy - bcy,
        "center_dist": center_dist,
        "edge_dist": edge_dist,
        "iou": iou,
        "cover_b_by_a": inter / area_b,
        "cover_a_by_b": inter / area_a,
        "area_a": area_a,
        "area_b": area_b,
    }


def compute_spatial_relations(
    box_a: Sequence[float],
    box_b: Sequence[float],
    config: BasiraConfig,
) -> Tuple[List[str], Dict[str, float]]:
    """Computes deterministic geometric relations of `box_a` relative to `box_b`."""
    if not (_is_valid_norm_box(box_a) and _is_valid_norm_box(box_b)):
        return [], {"iou": 0.0, "edge_dist": 1.0, "center_dist": 1.0}

    m = _box_metrics(box_a, box_b)
    if m["edge_dist"] > config.rel_max_pair_dist_norm and m["iou"] <= 0.0:
        return [], m

    rels: List[str] = []

    # Directional relationships (subject relative to object)
    margin = config.rel_direction_margin_norm
    if m["dx"] < -margin:
        rels.append("LEFT_OF")
    elif m["dx"] > margin:
        rels.append("RIGHT_OF")

    if m["dy"] < -margin:
        rels.append("ABOVE")
    elif m["dy"] > margin:
        rels.append("BELOW")

    # Geometric containment / overlap / proximity
    if m["cover_b_by_a"] >= config.rel_containment_thresh and m["area_a"] > m["area_b"]:
        rels.append("CONTAINS")
    if m["cover_a_by_b"] >= config.rel_containment_thresh and m["area_b"] > m["area_a"]:
        rels.append("INSIDE")

    if m["iou"] >= config.rel_overlap_iou_thresh:
        rels.append("OVERLAPPING")

    if m["edge_dist"] <= config.rel_near_dist_norm:
        rels.append("NEAR")

    return rels, m


class SceneRelationshipAnalyzer:
    """Computes per-frame spatial relationships and aggregates temporal relationship histories."""

    def __init__(self, config: BasiraConfig) -> None:
        self.config = config
        self.observations: List[SpatialRelationshipObservation] = []
        self._rel_history: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self._pair_states: Dict[Tuple[str, str], List[str]] = {}
        self._sampled_timestamps: List[float] = []

    def analyze_frame(
        self,
        sampled_frame_idx: int,
        raw_frame_idx: int,
        timestamp_sec: float,
        target_detections: List[Dict[str, Any]],
        context_detections: List[Dict[str, Any]],
        include_context_pairs: bool = True,
    ) -> List[SpatialRelationshipObservation]:
        """Analyzes Target <-> Context (and optionally Context <-> Context) pairs for one frame."""
        frame_obs: List[SpatialRelationshipObservation] = []
        ts = float(timestamp_sec)
        self._sampled_timestamps.append(ts)

        pairs: List[Tuple[Dict[str, Any], str, Dict[str, Any], str]] = []
        for t in target_detections:
            for c in context_detections:
                pairs.append((t, "target", c, "context"))

        if include_context_pairs and len(context_detections) >= 2:
            for i in range(len(context_detections)):
                for j in range(i + 1, len(context_detections)):
                    pairs.append((context_detections[i], "context", context_detections[j], "context"))

        for subj, s_role, obj, o_role in pairs:
            s_uid = subj.get("object_uid")
            o_uid = obj.get("object_uid")
            if not s_uid or not o_uid or s_uid == o_uid:
                continue
            s_box = subj.get("bbox_norm", [])
            o_box = obj.get("bbox_norm", [])
            rels, m = compute_spatial_relations(s_box, o_box, self.config)
            if not rels:
                continue

            pair_key = (str(s_uid), str(o_uid))
            state_sig = "+".join(rels)
            state_list = self._pair_states.setdefault(pair_key, [])
            if not state_list or state_list[-1] != state_sig:
                state_list.append(state_sig)

            for rtype in rels:
                obs = SpatialRelationshipObservation(
                    sampled_frame_idx=sampled_frame_idx,
                    raw_frame_idx=raw_frame_idx,
                    timestamp_sec=ts,
                    subject_uid=str(s_uid),
                    subject_track_id=int(subj["track_id"]),
                    subject_class_name=str(subj["class_name"]),
                    subject_role=s_role,
                    relation_type=rtype,
                    object_uid=str(o_uid),
                    object_track_id=int(obj["track_id"]),
                    object_class_name=str(obj["class_name"]),
                    object_role=o_role,
                    iou=round(float(m["iou"]), 4),
                    edge_distance_norm=round(float(m["edge_dist"]), 4),
                    center_distance_norm=round(float(m["center_dist"]), 4),
                )
                frame_obs.append(obs)
                self.observations.append(obs)

                h_key = (str(s_uid), str(o_uid), rtype)
                if h_key not in self._rel_history:
                    self._rel_history[h_key] = {
                        "subject_uid": str(s_uid),
                        "subject_track_id": int(subj["track_id"]),
                        "subject_class_name": str(subj["class_name"]),
                        "subject_role": s_role,
                        "object_uid": str(o_uid),
                        "object_track_id": int(obj["track_id"]),
                        "object_class_name": str(obj["class_name"]),
                        "object_role": o_role,
                        "relation_type": rtype,
                        "first_seen_sec": ts,
                        "last_seen_sec": ts,
                        "observation_count": 1,
                        "observed_timestamps_sec": [ts],
                    }
                else:
                    rec = self._rel_history[h_key]
                    rec["first_seen_sec"] = min(rec["first_seen_sec"], ts)
                    rec["last_seen_sec"] = max(rec["last_seen_sec"], ts)
                    rec["observation_count"] += 1
                    rec["observed_timestamps_sec"].append(ts)

        return frame_obs

    def export_temporal_summaries(self) -> List[TemporalRelationshipSummary]:
        """Exports chronological temporal summaries of observed relationships."""
        summaries: List[TemporalRelationshipSummary] = []
        for idx, (h_key, rec) in enumerate(sorted(self._rel_history.items(), key=lambda kv: (kv[1]["first_seen_sec"], kv[0]))):
            pair_key = (rec["subject_uid"], rec["object_uid"])
            first_t = rec["first_seen_sec"]
            last_t = rec["last_seen_sec"]
            elapsed = max(0.0, round(last_t - first_t, 4))
            obs_ts = sorted(rec["observed_timestamps_sec"])
            frames_in_span = sum(1 for t in self._sampled_timestamps if first_t <= t <= last_t)
            multi_obs = rec["observation_count"] >= 2
            all_sampled = multi_obs and (frames_in_span == rec["observation_count"])
            summaries.append(
                TemporalRelationshipSummary(
                    relationship_id=f"rel_{idx + 1:04d}",
                    subject_uid=rec["subject_uid"],
                    subject_track_id=rec["subject_track_id"],
                    subject_class_name=rec["subject_class_name"],
                    subject_role=rec["subject_role"],
                    object_uid=rec["object_uid"],
                    object_track_id=rec["object_track_id"],
                    object_class_name=rec["object_class_name"],
                    object_role=rec["object_role"],
                    relation_type=rec["relation_type"],
                    first_seen_sec=round(first_t, 4),
                    last_seen_sec=round(last_t, 4),
                    duration_sec=elapsed,
                    elapsed_span_sec=elapsed,
                    observation_count=rec["observation_count"],
                    persists_across_frames=multi_obs,
                    observed_in_multiple_frames=multi_obs,
                    observed_on_all_sampled_frames=all_sampled,
                    continuous_persistence_proven=False,
                    observed_timestamps_sec=[round(t, 4) for t in obs_ts],
                    pair_state_history=list(self._pair_states.get(pair_key, [])),
                )
            )
        return summaries
