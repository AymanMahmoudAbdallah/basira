"""Module F: Event-Adaptive Relevant Video Clip & Timestamped Frame Selection (Phase 4).

Selects chronological video segments around Phase 3 `TemporalEvent` timestamps and
transition intervals (`possible_transition_start_sec` .. `possible_transition_end_sec`),
allocates `max_vlm_frames` across all segments with unused-budget redistribution so
later events are never starved, prioritizes transition-focused and visually diverse
frames, and returns untouched original BGR frames with preserved `frame_idx` and
timestamps. Provides a uniform video-wide fallback when no temporal events exist.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from app.core.logging import get_logger
from app.core.vlm_config import Phase2Config
from app.schemas.understanding import SelectedClipSegment, SelectedFrameMeta, TemporalEvent
from app.schemas.video import VideoMetadata
from app.services.video_upload import VideoValidationError

logger = get_logger("basira.clip_selector")

# Documented event transition importance weights for budget allocation:
# Interaction-loss and interaction transitions carry the strongest causal evidence
# for object removal/handling, followed by disappearance/reappearance and baseline presence.
EVENT_PRIORITY_WEIGHTS: Dict[str, float] = {
    "POSSIBLE_INTERACTION_LOSS": 2.5,
    "POSSIBLE_INTERACTION": 2.2,
    "POSSIBLE_DISAPPEARANCE": 2.0,
    "DISAPPEARANCE": 2.0,
    "REAPPEARANCE": 1.8,
    "POSSIBLE_PICKUP": 1.5,
    "POSSIBLE_CARRIED": 1.5,
    "POSSIBLE_PLACEMENT": 1.5,
    "OCCLUSION": 1.4,
    "MOVEMENT": 1.2,
    "FIRST_APPEARANCE": 1.0,
}


@dataclass
class SelectedFramePayload:
    """In-memory sampled frame bound to its metadata (untouched original BGR frame)."""

    meta: SelectedFrameMeta
    frame_bgr: np.ndarray


def _luma_signature(frame_bgr: np.ndarray) -> np.ndarray:
    """Lightweight 32x32 grayscale signature for diversity filtering (does not mutate `frame_bgr`)."""
    small = cv2.resize(frame_bgr, (32, 32), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _visual_diff(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.mean(np.abs(sig_a - sig_b))) / 255.0


class ClipSelector:
    """Selects event-adaptive chronological segments and untouched original frames for VLM inference."""

    def __init__(self, config: Phase2Config) -> None:
        self.config = config
        self.last_selection_diagnostics: Dict[str, Any] = {}

    def _event_window_and_anchors(
        self, evt: TemporalEvent, duration: float
    ) -> Tuple[float, float, float, List[Tuple[float, str]]]:
        """Computes [start_t, end_t], priority weight, and transition anchor timestamps for `evt`."""
        points = [evt.timestamp_sec]
        if evt.first_seen_sec is not None:
            points.append(evt.first_seen_sec)
        if evt.last_seen_sec is not None:
            points.append(evt.last_seen_sec)
        if evt.possible_transition_start_sec is not None:
            points.append(evt.possible_transition_start_sec)
        if evt.possible_transition_end_sec is not None:
            points.append(evt.possible_transition_end_sec)

        min_t = min(points)
        max_t = max(points)
        start_t = max(0.0, min_t - self.config.pre_context_sec)
        end_t = max_t + self.config.post_context_sec
        if duration > 0.0:
            end_t = min(duration, end_t)
        end_t = max(start_t, end_t)

        anchors: List[Tuple[float, str]] = [
            (start_t, "pre_event"),
            (evt.timestamp_sec, "onset"),
        ]
        if evt.last_seen_sec is not None and abs(evt.last_seen_sec - evt.timestamp_sec) > 0.05:
            anchors.append((evt.last_seen_sec, "last_supporting"))
        if evt.observed_timestamps_sec:
            mid_obs = evt.observed_timestamps_sec[len(evt.observed_timestamps_sec) // 2]
            anchors.append((mid_obs, "transition_evidence"))
        if (
            evt.possible_transition_start_sec is not None
            and evt.possible_transition_end_sec is not None
            and (evt.possible_transition_end_sec - evt.possible_transition_start_sec) > 0.2
        ):
            t_s = evt.possible_transition_start_sec
            t_e = min(duration, evt.possible_transition_end_sec) if duration > 0.0 else evt.possible_transition_end_sec
            for frac in (0.25, 0.50, 0.75):
                anchors.append((round(t_s + frac * (t_e - t_s), 4), "transition_interval"))
        anchors.append((end_t, "post_event"))

        weight = EVENT_PRIORITY_WEIGHTS.get(evt.event_type, 1.0)
        return start_t, end_t, weight, anchors

    def plan_segments(
        self,
        events: List[TemporalEvent],
        video_metadata: VideoMetadata,
    ) -> List[SelectedClipSegment]:
        duration = max(0.0, float(video_metadata.duration_sec))
        if not events:
            end_t = duration if duration > 0.0 else 1.0
            return [
                SelectedClipSegment(
                    segment_id=f"seg_fallback_{uuid.uuid4().hex[:8]}",
                    start_sec=0.0,
                    end_sec=round(end_t, 3),
                    trigger_event_ids=[],
                    is_fallback=True,
                    priority_weight=1.0,
                    anchor_timestamps_sec=[],
                )
            ]

        raw_windows: List[Tuple[float, float, str, float, List[Tuple[float, str]]]] = []
        for evt in events:
            s_t, e_t, w, anchors = self._event_window_and_anchors(evt, duration)
            raw_windows.append((s_t, e_t, evt.event_id, w, anchors))

        raw_windows.sort(key=lambda item: item[0])
        # Track (start, end, event_ids, base_max_weight, bonus_weight, anchors)
        # Cap cumulative density bonus at +0.45 so many low-priority events cannot outrank interaction-loss.
        merged: List[Tuple[float, float, List[str], float, float, List[float]]] = []
        for s_t, e_t, eid, w, anchors in raw_windows:
            anchor_ts = [a[0] for a in anchors]
            if not merged:
                merged.append((s_t, e_t, [eid], w, 0.0, sorted({round(t, 4) for t in anchor_ts})))
                continue
            prev_s, prev_e, prev_ids, prev_base_w, prev_bonus, prev_anchors = merged[-1]
            if s_t <= (prev_e + self.config.merge_gap_sec):
                new_base_w = max(prev_base_w, w)
                new_bonus = min(0.45, prev_bonus + 0.15)
                merged[-1] = (
                    prev_s,
                    max(prev_e, e_t),
                    [*prev_ids, eid],
                    new_base_w,
                    new_bonus,
                    sorted({round(t, 4) for t in [*prev_anchors, *anchor_ts]}),
                )
            else:
                merged.append((s_t, e_t, [eid], w, 0.0, sorted({round(t, 4) for t in anchor_ts})))

        return [
            SelectedClipSegment(
                segment_id=f"seg_{idx + 1}_{uuid.uuid4().hex[:6]}",
                start_sec=round(s_t, 3),
                end_sec=round(e_t, 3),
                trigger_event_ids=eids,
                is_fallback=False,
                priority_weight=round(base_w + bonus_w, 3),
                anchor_timestamps_sec=anchors,
            )
            for idx, (s_t, e_t, eids, base_w, bonus_w, anchors) in enumerate(merged)
        ]

    def _allocate_segment_quotas(
        self,
        segments: List[SelectedClipSegment],
        total_budget: int,
        available_counts: Optional[Dict[str, int]] = None,
    ) -> Dict[str, int]:
        """Distributes `total_budget` across segments with priority/duration weighting and redistribution."""
        if not segments or total_budget <= 0:
            return {s.segment_id: 0 for s in segments}

        eligible = [
            s for s in segments
            if available_counts is None or available_counts.get(s.segment_id, 0) > 0
        ]
        quotas: Dict[str, int] = {s.segment_id: 0 for s in segments}
        if not eligible:
            return quotas

        n = len(eligible)
        if total_budget <= n:
            # Group by descending priority_weight; for any tie group larger than remaining slots,
            # spread picks evenly across the timeline instead of biasing toward early indices.
            by_prio: Dict[float, List[int]] = {}
            for i, seg in enumerate(eligible):
                w = round(float(getattr(seg, "priority_weight", 1.0)), 4)
                by_prio.setdefault(w, []).append(i)

            chosen_indices: List[int] = []
            slots_left = total_budget
            for w in sorted(by_prio.keys(), reverse=True):
                if slots_left <= 0:
                    break
                group = by_prio[w]
                if len(group) <= slots_left:
                    chosen_indices.extend(group)
                    slots_left -= len(group)
                else:
                    pick_pos = np.linspace(0, len(group) - 1, num=slots_left, dtype=int)
                    for pos in pick_pos:
                        chosen_indices.append(group[int(pos)])
                    slots_left = 0

            for idx in sorted(set(chosen_indices)):
                quotas[eligible[idx].segment_id] = 1
            return quotas

        # Guarantee at least 1 frame per eligible segment so later events are never starved
        for s in eligible:
            cap = available_counts[s.segment_id] if available_counts is not None else total_budget
            quotas[s.segment_id] = min(1, cap)

        remaining = total_budget - sum(quotas.values())
        if remaining <= 0:
            return quotas

        # Weight remainder by priority_weight * sqrt(duration + 0.5) so long segments don't monopolize
        weights = [
            max(0.1, float(getattr(s, "priority_weight", 1.0))) * ((max(0.2, s.end_sec - s.start_sec)) ** 0.5)
            for s in eligible
        ]
        total_w = sum(weights)
        for s, w in zip(eligible, weights):
            if remaining <= 0:
                break
            cap = available_counts[s.segment_id] if available_counts is not None else total_budget
            extra = min(int((w / total_w) * remaining), max(0, cap - quotas[s.segment_id]))
            quotas[s.segment_id] += extra

        # Redistribute any leftover budget round-robin by priority to segments with remaining capacity
        remaining = total_budget - sum(quotas.values())
        ordered = sorted(eligible, key=lambda s: -float(getattr(s, "priority_weight", 1.0)))
        progressed = True
        while remaining > 0 and progressed:
            progressed = False
            for s in ordered:
                if remaining <= 0:
                    break
                cap = available_counts[s.segment_id] if available_counts is not None else total_budget
                if quotas[s.segment_id] < cap:
                    quotas[s.segment_id] += 1
                    remaining -= 1
                    progressed = True

        return quotas

    def _select_frames_for_segment(
        self,
        seg: SelectedClipSegment,
        candidates: List[Tuple[int, float, np.ndarray]],
        quota: int,
        global_used: Set[int],
        min_visual_diff: float = 0.015,
    ) -> List[Tuple[int, float, str, float]]:
        """Selects up to `quota` unique (raw_idx, ts_sec, role, priority) within `seg`."""
        avail = [(ridx, ts, sig) for (ridx, ts, sig) in candidates if ridx not in global_used]
        if not avail or quota <= 0:
            return []
        if len(avail) <= quota:
            return [
                (ridx, ts, "fallback_uniform" if seg.is_fallback else "segment_all", float(seg.priority_weight))
                for ridx, ts, _ in avail
            ]

        chosen: List[Tuple[int, float, str, float]] = []
        chosen_sigs: List[np.ndarray] = []
        chosen_ridxs: Set[int] = set()

        def _pick(ridx: int, ts: float, sig: np.ndarray, role: str, prio: float) -> None:
            chosen.append((ridx, ts, role, prio))
            chosen_sigs.append(sig)
            chosen_ridxs.add(ridx)

        if seg.is_fallback:
            pick_positions = np.linspace(0, len(avail) - 1, num=quota, dtype=int)
            for pos in pick_positions:
                ridx, ts, sig = avail[int(pos)]
                if ridx not in chosen_ridxs:
                    _pick(ridx, ts, sig, "fallback_uniform", 1.0)
            return chosen

        # 1. Anchor-focused selection spread across the FULL anchor timeline (prevents early-anchor starvation)
        anchors = sorted(set(float(a) for a in (seg.anchor_timestamps_sec or [seg.start_sec, (seg.start_sec + seg.end_sec) * 0.5, seg.end_sec])))
        min_spacing = max(0.0, float(getattr(self.config, "min_frame_spacing_sec", 0.35)))
        if len(anchors) > quota:
            # Always preserve first and last anchors when quota >= 2, spreading remaining evenly
            if quota == 1:
                selected_anchor_indices = [len(anchors) // 2]
            else:
                selected_anchor_indices = sorted(set(int(round(x)) for x in np.linspace(0, len(anchors) - 1, num=quota)))
            target_anchors = [(idx, anchors[idx]) for idx in selected_anchor_indices]
        else:
            target_anchors = list(enumerate(anchors))

        for a_idx, target_ts in target_anchors:
            if len(chosen) >= quota:
                break
            remaining = [item for item in avail if item[0] not in chosen_ridxs]
            if not remaining:
                break
            spaced = [
                item for item in remaining
                if all(abs(item[1] - c_ts) >= min_spacing for _, c_ts, _, _ in chosen)
            ] if (chosen and min_spacing > 0.0) else remaining
            pool = spaced if spaced else remaining
            best_item = min(pool, key=lambda item: abs(item[1] - target_ts))
            role = "onset" if a_idx == 1 else ("post_event" if a_idx == len(anchors) - 1 else ("transition_interval" if a_idx > 1 else "pre_event"))
            _pick(best_item[0], best_item[1], best_item[2], role, float(seg.priority_weight))

        # 2. Fill remaining quota with visually diverse, temporally spread frames
        while len(chosen) < quota:
            remaining = [item for item in avail if item[0] not in chosen_ridxs]
            if not remaining:
                break
            # Prefer frames with visual change > min_visual_diff AND max temporal gap from already chosen
            best_diverse = None
            best_score = -1.0
            spaced_rem = [
                item for item in remaining
                if all(abs(item[1] - c_ts) >= min_spacing for _, c_ts, _, _ in chosen)
            ] if (chosen and min_spacing > 0.0) else remaining
            div_pool = spaced_rem if spaced_rem else remaining
            for ridx, ts, sig in div_pool:
                min_t_gap = min(abs(ts - c_ts) for _, c_ts, _, _ in chosen)
                min_v_diff = min(_visual_diff(sig, c_sig) for c_sig in chosen_sigs) if chosen_sigs else 1.0
                v_bonus = min_v_diff if min_v_diff >= min_visual_diff else 0.0
                score = min_t_gap + 2.0 * v_bonus
                if score > best_score:
                    best_score = score
                    best_diverse = (ridx, ts, sig)
            if best_diverse is None:
                break
            _pick(best_diverse[0], best_diverse[1], best_diverse[2], "temporal_diversity", float(seg.priority_weight) * 0.8)

        return chosen

    def extract_frames_for_segments(
        self,
        video_path: Path,
        segments: List[SelectedClipSegment],
        video_metadata: VideoMetadata,
    ) -> Tuple[List[SelectedClipSegment], List[SelectedFramePayload]]:
        """Streams video to index candidate frames, allocates budget, and decodes untouched original frames."""
        if not video_path.exists():
            raise VideoValidationError(f"Video file not found for clip selection: {video_path}")
        if not segments:
            return segments, []

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise VideoValidationError(f"Unable to open video for clip selection: {video_path}")

        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or video_metadata.fps or 10.0)
        if native_fps <= 0.0:
            native_fps = 10.0

        # Pass 1: Index (raw_idx, ts_sec, luma_sig) per segment + lightweight global timeline samples
        seg_candidates: Dict[str, List[Tuple[int, float, np.ndarray]]] = {s.segment_id: [] for s in segments}
        timeline_candidates: List[Tuple[int, float, np.ndarray]] = []
        sample_stride = max(1, int(round(native_fps / max(0.5, float(getattr(self.config, "clip_sample_fps", 2.0))))))
        raw_idx = 0
        last_ts_seen = 0.0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    break
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                ts_sec = (pos_msec / 1000.0) if (pos_msec > 0.0 or raw_idx == 0) else (raw_idx / native_fps)
                ts_sec = round(ts_sec, 4)
                last_ts_seen = max(last_ts_seen, ts_sec)

                matching_segs = [
                    s for s in segments if (s.start_sec - 1e-4) <= ts_sec <= (s.end_sec + 1e-4)
                ]
                if matching_segs or (raw_idx % sample_stride == 0):
                    sig = _luma_signature(frame)
                    if matching_segs:
                        for seg in matching_segs:
                            seg_candidates[seg.segment_id].append((raw_idx, ts_sec, sig))
                    if raw_idx % sample_stride == 0:
                        timeline_candidates.append((raw_idx, ts_sec, sig))
                raw_idx += 1
        finally:
            cap.release()

        total_budget = max(1, int(self.config.max_vlm_frames))
        is_fallback = any(seg.is_fallback for seg in segments)
        if is_fallback:
            fb_target = min(total_budget, max(1, int(self.config.fallback_frame_count)))
            quotas = {segments[0].segment_id: min(fb_target, len(seg_candidates[segments[0].segment_id]))}
        else:
            avail_counts = {sid: len(cands) for sid, cands in seg_candidates.items()}
            quotas = self._allocate_segment_quotas(segments, total_budget, available_counts=avail_counts)

        # Select unique frame indices across segments (priority order, then chronological assembly)
        global_used: Set[int] = set()
        selected_plan: Dict[int, Tuple[SelectedClipSegment, float, str, float]] = {}
        ordered_segs = sorted(
            segments,
            key=lambda s: (-float(getattr(s, "priority_weight", 1.0)), s.start_sec),
        )
        for seg in ordered_segs:
            q = quotas.get(seg.segment_id, 0)
            picks = self._select_frames_for_segment(
                seg=seg,
                candidates=seg_candidates.get(seg.segment_id, []),
                quota=q,
                global_used=global_used,
            )
            for ridx, ts, role, prio in picks:
                if ridx not in global_used and len(selected_plan) < total_budget:
                    global_used.add(ridx)
                    selected_plan[ridx] = (seg, ts, role, prio)

        # Redistribute any remaining budget if overlapping segments shared frame indices
        if len(selected_plan) < total_budget and not is_fallback:
            for seg in ordered_segs:
                if len(selected_plan) >= total_budget:
                    break
                rem_budget = total_budget - len(selected_plan)
                extra_picks = self._select_frames_for_segment(
                    seg=seg,
                    candidates=seg_candidates.get(seg.segment_id, []),
                    quota=rem_budget,
                    global_used=global_used,
                )
                for ridx, ts, role, prio in extra_picks:
                    if ridx not in global_used and len(selected_plan) < total_budget:
                        global_used.add(ridx)
                        selected_plan[ridx] = (seg, ts, role, prio)

        # Timeline coverage safeguard: ensure late-video / uncovered intervals are represented
        duration_sec = max(float(video_metadata.duration_sec or 0.0), last_ts_seen)
        use_safeguard = bool(getattr(self.config, "timeline_coverage_safeguard", True))
        max_tail_gap = float(getattr(self.config, "complete_coverage_max_tail_gap_sec", 2.5))
        if use_safeguard and not is_fallback and selected_plan and timeline_candidates and total_budget >= 4 and duration_sec > 0.0:
            selected_ts = sorted(v[1] for v in selected_plan.values())
            tail_gap = duration_sec - selected_ts[-1]
            if tail_gap > max_tail_gap:
                tail_start = max(selected_ts[-1] + 0.5, duration_sec - max(tail_gap, 3.0))
                tail_pool = [c for c in timeline_candidates if c[0] not in global_used and c[1] >= tail_start]
                if tail_pool:
                    n_tail = min(len(tail_pool), max(1, min(3, total_budget // 5)))
                    pick_pos = sorted(set(int(round(x)) for x in np.linspace(0, len(tail_pool) - 1, num=n_tail)))
                    # Make room if already at total_budget by trimming densest/lowest-priority frames (keeping >=1 per segment)
                    seg_counts: Dict[str, int] = {}
                    for _, (s_obj, _, _, _) in selected_plan.items():
                        seg_counts[s_obj.segment_id] = seg_counts.get(s_obj.segment_id, 0) + 1
                    for pos in pick_pos:
                        cand_ridx, cand_ts, _ = tail_pool[pos]
                        if len(selected_plan) >= total_budget:
                            # Find a replaceable frame from a segment with >1 frames, preferring temporal_diversity
                            replaceable = [
                                (r, v) for r, v in selected_plan.items()
                                if seg_counts.get(v[0].segment_id, 0) > 1
                            ]
                            if not replaceable:
                                break
                            drop_ridx, drop_val = min(
                                replaceable,
                                key=lambda kv: (0 if kv[1][2] == "temporal_diversity" else 1, kv[1][3]),
                            )
                            selected_plan.pop(drop_ridx)
                            global_used.discard(drop_ridx)
                            seg_counts[drop_val[0].segment_id] -= 1
                        target_seg = min(segments, key=lambda s: abs(s.end_sec - cand_ts))
                        global_used.add(cand_ridx)
                        selected_plan[cand_ridx] = (target_seg, cand_ts, "timeline_coverage_tail", float(target_seg.priority_weight))

        if not selected_plan:
            self.last_selection_diagnostics = {
                "video_duration_sec": duration_sec,
                "total_source_frames": raw_idx,
                "planned_segments": [{"segment_id": s.segment_id, "start_sec": s.start_sec, "end_sec": s.end_sec} for s in segments],
                "segment_quotas": quotas,
                "selected_frame_indices": [],
                "selected_timestamps_sec": [],
                "timeline_coverage_ratio": 0.0,
            }
            return segments, []

        # Pass 2: Decode ONLY selected raw_idx frames as untouched original BGR arrays
        collected: List[SelectedFramePayload] = []
        max_needed = max(selected_plan.keys())
        cap2 = cv2.VideoCapture(str(video_path))
        if not cap2.isOpened():
            cap2.release()
            raise VideoValidationError(f"Unable to reopen video for frame decoding: {video_path}")

        cur_idx = 0
        try:
            while cur_idx <= max_needed:
                ok, frame = cap2.read()
                if not ok or frame is None or frame.size == 0:
                    break
                if cur_idx in selected_plan:
                    seg, ts_sec, role, prio = selected_plan[cur_idx]
                    h, w = frame.shape[:2]
                    fmeta = SelectedFrameMeta(
                        frame_idx=cur_idx,
                        timestamp_sec=ts_sec,
                        width=w,
                        height=h,
                        reason="fallback_uniform_sampling" if seg.is_fallback else f"segment:{seg.segment_id}:{role}",
                        segment_id=seg.segment_id,
                        event_ids=list(seg.trigger_event_ids),
                        priority=round(prio, 3),
                        selection_role=role,
                    )
                    seg.frames.append(fmeta)
                    collected.append(SelectedFramePayload(meta=fmeta, frame_bgr=frame))
                cur_idx += 1
        finally:
            cap2.release()

        collected.sort(key=lambda p: p.meta.timestamp_sec)
        sel_ts = [round(p.meta.timestamp_sec, 4) for p in collected]
        cov_ratio = round((sel_ts[-1] - sel_ts[0]) / duration_sec, 4) if (duration_sec > 0.0 and len(sel_ts) >= 2) else 0.0
        self.last_selection_diagnostics = {
            "video_duration_sec": round(duration_sec, 4),
            "total_source_frames": raw_idx,
            "planned_segments": [{"segment_id": s.segment_id, "start_sec": s.start_sec, "end_sec": s.end_sec} for s in segments],
            "segment_quotas": quotas,
            "selected_frame_indices": [int(p.meta.frame_idx) for p in collected],
            "selected_timestamps_sec": sel_ts,
            "timeline_coverage_ratio": cov_ratio,
        }
        logger.info(
            f"ClipSelector extracted {len(collected)} untouched original frames across {len(segments)} segment(s) "
            f"(fallback={is_fallback}, budget={total_budget}, span={sel_ts[0]:.2f}s..{sel_ts[-1]:.2f}s)."
        )
        return segments, collected
